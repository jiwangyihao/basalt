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
        self.old = np.array([3,2,1,0,d.cl.HOT,*range(4,30)],dtype="<u4")
        self.old.tofile(self.root/"old")
        bits = bytes([16,0,0,0])
        (self.root/"mask").write_bytes(bits)
        pin = hashlib.sha256(bits).hexdigest()
        m = patch.object(d.cl,"MASK_PIN",pin)
        m.start(); self.addCleanup(m.stop)
        identity = dict(model="fixture",hashParams={"seed":1},schema="CR11",mask=pin)
        self.cfg = dict(identity_spec=identity,previous="old",previous_version="v0",map_version="v1",
                        mask="mask",mask_sha256=pin,purpose="format-test",previous_sha256=hashlib.sha256(self.old).hexdigest(),
                        base_version="base",weights=dict(alpha=.2,half_life_days=14,K=32),
                        data_cutoff_bjt="2026-12-31T00:00:00+08:00",run_id=str(uuid.UUID(int=1)))
        self.freeze("public",[dict(identity_spec=identity,base_version="base",
                                   row_freq={"0":5,"1":2,"2":2,"3":1},edge_freq={"0:1":1,"0:2":1})])
        self.days = [dict(identity_spec=identity,stream_id=str(uuid.UUID(int=5)),batch_seq=i,frames=1,
                          run_id=str(uuid.UUID(int=i)),day_bjt=day,row_freq={str(i):2,"2":2},edge_freq={f"{i}:2":1})
                     for i,day in enumerate(["2026-12-16","2026-12-30"])]
        self.freeze("daily",self.days)

    def freeze(self,key,data):
        body = b"".join(json.dumps(x).encode()+bytes([10]) for x in data)
        (self.root/key).write_bytes(body)
        self.cfg[key] = key
        self.cfg[key+"_sha256"] = hashlib.sha256(body).hexdigest()

    def run_build(self):
        path = self.root/"config"
        path.write_text(json.dumps(self.cfg))
        return d.build(path,self.root,len(self.old),1)

    def test_pack_pages_and_tail(self):
        f = np.zeros(114, np.uint64)
        f[[29, 59, 58, 112]] = [2, 5, 5, 9]
        p = d.permutation(f)
        self.assertEqual(list(p[[58,59,29]]), [0,1,2])
        np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))
        np.testing.assert_array_equal(p[:28], np.arange(56,84))
        np.testing.assert_array_equal(p[84:], np.arange(84,114))
        np.testing.assert_array_equal(p, d.permutation(f))
        with self.assertRaisesRegex(ValueError,"eligible"): d.permutation(f*0)

    def test_replay_and_publish(self):
        one = self.run_build()
        with self.assertRaisesRegex(ValueError,"immutable"): self.run_build()
        self.cfg["map_version"] = "v2"
        self.freeze("daily",self.days[::-1])
        two = self.run_build()
        self.assertEqual(one["map_sha256"],two["map_sha256"])
        out = np.fromfile(self.root/"v2/map.bin","<u4")
        self.assertEqual(list(out[[0,2,6,5]]),[2,0,5,4])
        for v in ("v1","v2"): (self.root/v).chmod(0o700)

    def test_threshold_backoff(self):
        freq = np.arange(56, dtype=np.uint64)
        for winner in (2, 3, 5, None):
            seen = []
            def assess(slots, threshold):
                seen.append(threshold)
                np.testing.assert_array_equal(slots, d.permutation(freq, threshold))
                return dict(passed=threshold == winner, production_base=[1,1,100],
                            production_trial=[1,1,99])
            if winner is None:
                with self.assertRaisesRegex(ValueError, "budget"):
                    d.select(freq, [2,3,5], assess)
            else:
                self.assertEqual(d.select(freq, [2,3,5], assess)[0], winner)
            self.assertEqual(seen, [x for x in (2,3,5) if not winner or x<=winner])

    def test_gain_and_ladder(self):
        freq = np.arange(56, dtype=np.uint64)
        for ladder in ([], [2,2], [3,2], [True], [1], [2.5]):
            with self.assertRaisesRegex(ValueError, "ladder"): d.select(freq, ladder, None)
        def score(slots, threshold):
            return dict(passed=True, production_base=[2,3,10], production_trial=[1,1,12-threshold])
        self.assertEqual(d.select(freq, [2,4], score)[0],4)
        with self.assertRaisesRegex(ValueError,"gain"): d.select(freq,[2],score)

    def test_holdout_excludes_duplicates(self):
        import struct
        raw = b""
        for row in (0,1,1,2,0):
            raw += struct.pack("<12I",1,1,1,1,0x43523131,2,0,0,0,1,1,2**31+row)
        path = self.root/"snapshot"
        path.write_bytes(raw)
        split, held, windows = d.holdout(path)
        self.assertEqual(split,4)
        self.assertEqual(windows[0].tolist(),[0])
        freq = np.zeros(len(self.old)-1, np.uint64)
        d.ingest(path,dict(daily_sha256=hashlib.sha256(raw).hexdigest()),self.old,freq,split,held)
        self.assertEqual(list(freq[:4]),[0,1,2,0])

    def test_explicit_mask(self):
        with patch.object(d.cl, "MASK_PIN", "0"*64):
            self.assertEqual(self.run_build()["mask_sha256"], self.cfg["mask_sha256"])
        self.addCleanup((self.root/"v1").chmod, 0o700)
        self.cfg.update(map_version="bad", mask_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "identity"): self.run_build()

    def test_generation_rejection(self):
        import daily_host as host
        pin = self.cfg["mask_sha256"]
        cfg = dict(self.cfg, initial_bjt="2020-01-01T00:00:00+08:00", baseline="old",
                   baseline_sha256="a"*64, baseline_version="base", evaluation_sha256="e"*64,
                   stream_masks={"b"*64:pin})
        folder = self.root/"layouts"/"previous"
        folder.mkdir(parents=True)
        m = dict(cfg, purpose="candidate", data_cutoff_bjt="2020-01-02T00:00:00+08:00",
                 mask=str(self.root/"mask"), map_version=folder.name, map_sha256="d"*64)
        path = folder/"manifest.json"
        path.write_text(json.dumps(m))
        before = path.read_bytes()
        host.promote(self.root, folder)
        def mixed(path, start, end, streams, mask):
            with path.open("xb") as out:
                return host.freeze([key*64+b"|1|1|1|01000080" for key in (b"b", b"c")], out, streams, mask)
        with patch.object(host,"export",mixed), self.assertRaisesRegex(ValueError,"untrusted"):
            host.run(cfg,self.root)
        self.assertEqual((self.root/"latest").resolve(),folder)
        self.assertEqual(path.read_bytes(),before)
        cfg["baseline_sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError,"another generation"): host.run(cfg,self.root)

    def test_evaluation_pin_and_hot(self):
        import daily_host as host
        f = self.root/"windows"
        np.array([d.cl.HOT,4]*16,dtype="<u4").tofile(f)
        cfg = dict(evaluation=str(f),baseline=str(self.root/"old"),evaluation_sha256="0"*64)
        with self.assertRaisesRegex(ValueError,"evaluation digest"): host.evaluate(cfg,self.old,[1])
        cfg["evaluation_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,"invalid evaluation rows"): host.evaluate(cfg,self.old,[1])

    def test_formal_fragment(self):
        import daily_host as host
        import coldboot_formal as formal
        self.run_build()
        (self.root/"layouts").mkdir()
        folder = self.root/"layouts/v1"
        (self.root/"v1").rename(folder)
        self.addCleanup(folder.chmod,0o700)
        host.promote(self.root,folder)
        fragment, m = host.resolve(self.root)
        self.assertEqual(set(fragment), {"mask","mask_sha256","cold_layout"})
        launch = self.root/"launch"
        launch.write_text(json.dumps(dict(fragment, trunk_url="https://example.org/a",
            engram_url="https://example.org/b", root="runtime", expert_profile="p", proj_edit="e")))
        cfg = formal.config(launch)
        self.assertEqual(cfg["cold_layout"]["sha256"],m["map_sha256"])
        self.assertEqual(cfg["mask_sha256"], self.cfg["mask_sha256"])
        self.assertEqual(cfg["mask"],self.root/"mask")

    def test_cr11(self):
        import struct
        def load(words):
            raw = struct.pack("<11I", 1,1,1,len(words),0x43523131,2,0,0,0,1,len(words))
            raw += struct.pack("<%dI"%len(words),*words)
            p = self.root/"frames"
            p.write_bytes(raw)
            freq = np.zeros(len(self.old)-1,np.uint64)
            d.ingest(p,dict(daily_sha256=hashlib.sha256(raw).hexdigest()),self.old,freq)
            return freq
        self.assertEqual(list(load([2**31,0,1,2**31])[:6]),[0,0,1,2,0,0])
        for bad in ([1],[2**31+4],[2**31+31],[2**31]+[0]*8):
            with self.assertRaises(ValueError): load(bad)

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


class Host(unittest.TestCase):
    def test_pointer_and_retention(self):
        import daily_host as host
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for day in range(1, 4):
                folder = root/"layouts"/f"2027-01-0{day}"
                folder.mkdir(parents=True)
                (folder/"map.bin").touch()
                (folder/"manifest.json").write_text(json.dumps(dict(
                    mask=str(root/"mask"), mask_sha256="a"*64, identity_spec={"mask":"a"*64},
                    map_version=folder.name, map_sha256="b"*64, algorithm="pack-2-1")))
                host.promote(root, folder)
            host.prune(root, 2)
            self.assertFalse((root/"layouts/2027-01-01").exists())
            self.assertEqual(host.resolve(root)[1]["map_version"], folder.name)
            self.assertEqual(host.resolve(root,"2027-01-02")[1]["map_version"], "2027-01-02")

    def test_empty_and_over_budget(self):
        import daily_host as host
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(initial_bjt="2020-01-01T00:00:00+08:00", baseline="map",
                       baseline_sha256="a"*64, baseline_version="old", mask="mask", identity_spec={"mask":"b"*64},
                       mask_sha256="b"*64,stream_masks={"c"*64:"b"*64},evaluation_sha256="d"*64)
            for body in (b"", b"data"):
                def export(path, start, end, streams, pin):
                    path.write_bytes(body)
                    return hashlib.sha256(body).hexdigest(), list(streams)
                with patch.object(host, "export", export), patch.object(d,"build",return_value={"evaluation":{"passed":False}}), patch.object(
                        host, "evaluate", return_value={"passed":False}):
                    if body:
                        with self.assertRaisesRegex(ValueError, "budget"): host.run(cfg,root)
                    else:
                        self.assertEqual(host.run(cfg,root)["status"],"empty")
                self.assertFalse((root/"latest").is_symlink())
