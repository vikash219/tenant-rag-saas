import unittest,tempfile
from pathlib import Path
from fastapi.testclient import TestClient
import app
class Security(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory();app.DATA=Path(self.dir.name);self.c=TestClient(app.app)
        self.a=self.register("alice");self.b=self.register("bravo")
    def tearDown(self):self.c.close();self.dir.cleanup()
    def register(self,name):
        r=self.c.post("/api/register",json={"username":name,"password":"test-password-1234"});self.assertEqual(r.status_code,201,r.text);return {"Authorization":"Bearer "+r.json()["token"]}
    def upload(self,h,name,text):
        r=self.c.post("/api/documents",headers=h,files={"file":(name,text)});self.assertEqual(r.status_code,200,r.text);return r.json()
    def test_isolation_and_delete(self):
        x=self.upload(self.a,"a.txt","Internal ACME policy: annual leave is 30 days. unique-secret-omega.")
        self.upload(self.b,"b.txt","Bravo annual leave is 12 days.")
        r=self.c.post("/api/query",headers=self.b,json={"query":"unique secret omega annual leave","generate":False});self.assertEqual(r.status_code,200);self.assertNotIn("omega",r.text);self.assertTrue(all(y["doc_id"]!=x["id"] for y in r.json()["citations"]))
        self.assertEqual(self.c.delete("/api/documents/"+x["id"],headers=self.b).status_code,404)
        self.assertEqual(len(self.c.get("/api/documents",headers=self.a).json()),1)
        self.assertEqual(self.c.delete("/api/documents/"+x["id"],headers=self.a).status_code,200)
    def test_auth(self):
        self.assertEqual(self.c.get("/api/documents").status_code,401)
        self.assertEqual(self.c.post("/api/login",json={"username":"alice","password":"wrong-password-long"}).status_code,401)
        self.assertEqual(self.c.post("/api/logout",headers=self.a).status_code,200)
        self.assertEqual(self.c.get("/api/documents",headers=self.a).status_code,401)
    def test_tenant_dedupe(self):
        x=self.upload(self.a,"x.txt","same public text");y=self.upload(self.a,"y.txt","same public text");z=self.upload(self.b,"z.txt","same public text")
        self.assertEqual(x["id"],y["id"]);self.assertNotEqual(x["id"],z["id"])
    def test_injection_query(self):
        self.upload(self.a,"safe.txt","a word in a sample document")
        self.assertEqual(self.c.post("/api/query",headers=self.a,json={"query":'" OR * (SELECT x)',"generate":False}).status_code,200)
if __name__=="__main__":unittest.main()
