import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import uuid
import numpy as np
import daily_reorder as d


class Daily(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = np.array([3,2,1,0,d.cl.HOT,5,4],dtype="<u4")
        self.old.tofile(self.root/"old")
        bits = bytes([16])
        (self.root/"mask").write_bytes(bits)
        pin = hashlib.sha256(bits).hexdigest()
        m = patch.object(d.cl,"MASK_PIN",pin)
        m.start(); self.addCleanup(m.stop)
        identity = dict(model="fixture",hashParams={"seed":1},schema="CR11",mask=pin)
        self.cfg = dict(identity_spec=identity,previous="old",previous_version="v0",map_version="v1",
                        mask="mask",purpose="format-test",previous_sha256=hashlib.sha256(self.old).hexdigest(),
                        base_version="base",weights=dict(alpha=.2,half_life_days=14,K=32),
                        data_cutoff_bjt="2026-12-31T00:00:00+08:00",run_id=str(uuid.UUID(int=1)))
        self.freeze("public",[dict(identity_spec=identity,base_version="base",
                                   row_freq={"0":5,"1":2,"2":2,"3":1},edge_freq={"0:1":1,"0:2":1})])
        self.days = [dict(identity_spec=identity,stream_id=str(uuid.UUID(int=5)),batch_seq=i,frames=1,
                          run_id=str(uuid.UUID(int=i)),day_bjt=day,row_freq={str(i):2,"2":2},edge_freq={f"{i}:2":1})
                     for i,day in enumerate(["2026-12-16","2026-12-30"])]
        self.freeze("daily",self.days)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def freeze(self,key,data):
        body = b"".join(json.dumps(x).encode()+bytes([10]) for x in data)
        (self.root/key).write_bytes(body)
        self.cfg[key] = key
        self.cfg[key+"_sha256"] = hashlib.sha256(body).hexdigest()

    def run_build(self):
        path = self.root/"config"
        path.write_text(json.dumps(self.cfg))
        return d.build(path,self.root,7,1)

    def test_decay(self):
        self.assertEqual(d.load(self.db,self.root,self.cfg,self.old),(1,1))
        d.mix(self.db,self.old,self.cfg["weights"])
        scores = dict(self.db.execute("SELECT id,score FROM seeds"))
        self.assertAlmostEqual(sum(scores.values()),1)
        self.assertAlmostEqual(scores[0],.8*.5+.2/6)
        self.assertAlmostEqual(scores[1],.8*.2+.2/3)
        self.assertAlmostEqual(self.db.execute("SELECT score FROM edges WHERE a=0 AND b=2").fetchone()[0],.4+.2/3)

    def test_replay_and_publish(self):
        one = self.run_build()
        with self.assertRaisesRegex(ValueError,"immutable"): self.run_build()
        self.cfg["map_version"] = "v2"
        self.freeze("daily",self.days[::-1])
        two = self.run_build()
        self.assertEqual(one["map_sha256"],two["map_sha256"])
        out = np.fromfile(self.root/"v2/map.bin","<u4")
        self.assertEqual(list(out[[0,2,6,5]]),[0,1,4,5])
        for v in ("v1","v2"): (self.root/v).chmod(0o700)

    def test_tie_and_page_reset(self):
        db = self.db
        db.executescript("CREATE TABLE seeds(id,score,slot); CREATE TABLE edges(a,b,score,slot);")
        db.executemany("INSERT INTO seeds VALUES(?,?,?)",[(i,100-i,i) for i in range(31)])
        db.executemany("INSERT INTO edges VALUES(?,?,?,?)",[(0,1,1,2),(0,2,1,1),(27,30,10,30)])
        old = np.arange(31); old[1],old[2] = 2,1
        seq = list(d.order(db,old,2))
        self.assertEqual(seq[:3],[0,2,1]); self.assertEqual(seq[28],28)

    def test_zero(self):
        self.freeze("daily",self.days[:1])
        with self.assertRaisesRegex(ValueError,"zero increment"): self.run_build()
        self.assertFalse((self.root/"v1").exists())

    def test_missing(self):
        (self.root/"public").unlink()
        with self.assertRaises(FileNotFoundError): self.run_build()
        self.freeze("public",[])
        with self.assertRaisesRegex(ValueError,"missing public"): self.run_build()

    def test_invalid(self):
        self.freeze("daily",self.days*2)
        with self.assertRaises(sqlite3.IntegrityError): self.run_build()
        self.freeze("daily",[dict(self.days[1],row_freq={"4":1})])
        with self.assertRaisesRegex(ValueError,"hot row"): self.run_build()
        self.freeze("daily",self.days)
        self.cfg["daily_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"digest"): self.run_build()
