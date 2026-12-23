"""Single-process local application. Tenant scope derives exclusively from authenticated session."""
import os,sqlite3,secrets,uuid,hashlib,hmac,time,threading
from pathlib import Path
from fastapi import FastAPI,HTTPException,UploadFile,File,Depends
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from starlette.concurrency import run_in_threadpool
from engine import connect,document_text,ingest,search,remove,LocalGenerator
ROOT=Path(__file__).parent;DATA=Path(os.getenv("TENANT_RAG_DATA",str(ROOT/"private-data")));bearer=HTTPBearer(auto_error=False)
app=FastAPI(title="Tenant RAG SaaS",version="0.1.0")
def authdb():
    DATA.mkdir(mode=0o700,parents=True,exist_ok=True);c=sqlite3.connect(DATA/"auth.sqlite");c.row_factory=sqlite3.Row
    c.executescript("CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY,tenant TEXT UNIQUE,salt TEXT,password_hash TEXT);CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY,tenant TEXT,expires INTEGER);")
    return c
def pwd(password,salt):return hashlib.pbkdf2_hmac("sha256",password.encode(),bytes.fromhex(salt),600000).hex()
def token_hash(t):return hashlib.sha256(t.encode()).hexdigest()
def session(c,tenant):
    token=secrets.token_urlsafe(32);c.execute("INSERT INTO sessions VALUES(?,?,?)",(token_hash(token),tenant,int(time.time())+8*3600));return {"token":token,"tenant":tenant}
class User(BaseModel):
    username:str=Field(min_length=3,max_length=80)
    password:str=Field(min_length=12,max_length=128)
@app.post("/api/register",status_code=201)
def register(u:User):
    name=u.username.casefold().strip();salt=secrets.token_hex(16);tenant=uuid.uuid4().hex
    with authdb() as c:
        try:c.execute("INSERT INTO users VALUES(?,?,?,?)",(name,tenant,salt,pwd(u.password,salt)))
        except sqlite3.IntegrityError:raise HTTPException(409,"User already exists")
        return session(c,tenant)
@app.post("/api/login")
def login(u:User):
    with authdb() as c:
        r=c.execute("SELECT * FROM users WHERE username=?",(u.username.casefold().strip(),)).fetchone()
        digest=pwd(u.password,r["salt"] if r else "0"*32)
        if not r or not hmac.compare_digest(digest,r["password_hash"]):raise HTTPException(401,"Invalid credentials")
        return session(c,r["tenant"])
def scope(credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
    if not credentials:raise HTTPException(401,"Authentication required")
    with authdb() as c:r=c.execute("SELECT tenant FROM sessions WHERE token_hash=? AND expires>?",(token_hash(credentials.credentials),int(time.time()))).fetchone()
    if not r:raise HTTPException(401,"Invalid or expired session")
    return r["tenant"]
@app.post("/api/logout")
def logout(credentials:HTTPAuthorizationCredentials=Depends(bearer),tenant:str=Depends(scope)):
    with authdb() as c:c.execute("DELETE FROM sessions WHERE token_hash=?",(token_hash(credentials.credentials),))
    return {"ok":True}
def store(tenant):return connect(DATA/"tenants"/(tenant+".sqlite"))
@app.get("/api/documents")
def documents(tenant:str=Depends(scope)):
    with store(tenant) as c:return [dict(r) for r in c.execute("SELECT id,name FROM documents ORDER BY name,id")]
@app.post("/api/documents")
async def upload(file:UploadFile=File(...),tenant:str=Depends(scope)):
    raw=await file.read(5*1024*1024+1);name=Path(file.filename or "document.txt").name[:150]
    try:
        text=await run_in_threadpool(document_text,raw,name)
        with store(tenant) as c:id,created=ingest(c,uuid.uuid4().hex,name,text)
        return {"id":id,"name":name,"created":created}
    except ValueError as e:raise HTTPException(422,str(e))
    except Exception:raise HTTPException(422,"Could not ingest document")
@app.delete("/api/documents/{id}")
def delete(id:str,tenant:str=Depends(scope)):
    with store(tenant) as c:
        if not remove(c,id):raise HTTPException(404,"Document not found")
    return {"ok":True}
class Question(BaseModel):
    query:str=Field(min_length=2,max_length=500)
    generate:bool=True
model=None;lock=threading.Lock()
def generator():
    global model
    if not os.getenv("TENANT_RAG_MODEL"):return None
    with lock:
        if model is None:model=LocalGenerator(os.environ["TENANT_RAG_MODEL"])
    return model
@app.post("/api/query")
def query(body:Question,tenant:str=Depends(scope)):
    with store(tenant) as c:passages=search(c,body.query)
    g=generator() if body.generate else None
    if g:
        try:return {**g.answer(body.query,passages),"retrieved":len(passages),"mode":"local-llm"}
        except Exception:raise HTTPException(503,"Local inference failed")
    return {"answer":None,"citations":passages,"retrieved":len(passages),"status":"retrieval_only","mode":"retrieval"}
@app.get("/api/config")
def config():return {"llm_enabled":bool(os.getenv("TENANT_RAG_MODEL"))}
app.mount("/",StaticFiles(directory=ROOT/"docs",html=True),name="dashboard")
