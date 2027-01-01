import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import test_daily_reorder as fixture
import rollout_reorder as r
import cold_proof as proof


class Rollout(unittest.TestCase):
    def setUp(self):
        f = fixture.Daily()
        f.setUp(); self.addCleanup(f.doCleanups)
        self.root = f.root
        f.cfg["purpose"] = "candidate"
        self.m = f.run_build()
        self.folder = self.root/"v1"
        self.addCleanup(self.folder.chmod,0o700)
        self.config = self.root/"launch"
        self.old = dict(mask="mask",gen=7,cold_layout=dict(kind="reordered",path="old",sha256=f.cfg["previous_sha256"]))
        self.config.write_bytes(r.encode(self.old))
        self.pin = r.sha(self.config.read_bytes())
        p=patch.multiple(r.cl,N=len(f.old),H=1); p.start(); self.addCleanup(p.stop)

    def promote(self):
        return r.switch(self.config,self.root,self.pin,"v0",folder=self.folder,
                        approval=r.sha((self.folder/"manifest.json").read_bytes()),public=self.root/"public")

    def test_rollback(self):
        result=self.promote()
        self.assertEqual(json.loads(self.config.read_bytes())["gen"],7)
        r.switch(self.config,self.root,result["config_sha256"],"v1")
        self.assertEqual(json.loads(self.config.read_bytes()),self.old)

    def test_corrupt_previous(self):
        result=self.promote()
        (self.root/"old").write_bytes(bytes(28))
        with self.assertRaises(ValueError): r.switch(self.config,self.root,result["config_sha256"],"v1")
        self.assertEqual(r.sha(self.config.read_bytes()),result["config_sha256"])

    def test_cas(self):
        with ThreadPoolExecutor(2) as pool:
            errors=[f.exception() for f in [pool.submit(self.promote),pool.submit(self.promote)]]
        self.assertEqual(errors.count(None),1)
        self.assertIn("config CAS",str(errors))

    def test_invalid(self):
        path=self.folder/"manifest.json"
        for key,value in [("purpose","format-test"),("delta_frames",0),("mask_sha256","0"*64),
                          ("previous_sha256","0"*64),("public_sha256","0"*64),("code_sha","bad")]:
            path.chmod(0o600);path.write_bytes(r.encode({**self.m,key:value}));path.chmod(0o444)
            with self.subTest(key=key), self.assertRaises(ValueError): self.promote()
        self.assertEqual(r.sha(self.config.read_bytes()),self.pin)

    def test_failed_rename(self):
        with patch.object(os,"replace",side_effect=InterruptedError),self.assertRaises(InterruptedError):
            self.promote()
        self.assertEqual(r.sha(self.config.read_bytes()),self.pin)
        self.promote()

    def test_tamper(self):
        key=self.root/"cold-proof.key";key.write_bytes(os.urandom(32));key.chmod(0o600)
        src=(self.root/"old").stat(); layout=self.old["cold_layout"]
        with (self.root/"cold").open("w+b",buffering=0) as f:
            f.write(b"abc");fd=f.fileno()
            proof.attach(fd,proof.key(self.root),src,r.sha(b"source"),layout,r.sha(b"abc"))
            def verify():return proof.verify(fd,self.root,src,layout)
            self.assertEqual(verify()["target_bytes"],3)
            os.pwrite(fd,b"xyz",0)
            with self.assertRaisesRegex(ValueError,"content"):verify()
            os.pwrite(fd,b"abc",0)
            rec=json.loads(os.getxattr(fd,proof.ATTR));rec["body"]["source_cold_sha256"]="0"*64
            os.setxattr(fd,proof.ATTR,r.encode(rec))
            with self.assertRaisesRegex(ValueError,"authentication"):verify()
