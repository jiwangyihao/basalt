import hashlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import coldboot_formal as f
sys.path.insert(0,str(f.BASE))
from serve.engine.modelfile import KeeperModel
from serve.server import build_parser, model_settings

class Formal(unittest.TestCase):
    def test_admission(self):
        r=dict(sm="12.0",gpu_free=96<<30,ram_available=175<<30,disk_free=100<<30)
        f.admit(dict(reserve_mib=8192),r)
        for key in r:
            with self.assertRaises(RuntimeError):f.admit(dict(reserve_mib=8192),dict(r,**{key:0}))

    def test_pump(self):
        class Sink(io.BytesIO):
            def close(self):self.result=self.getvalue();super().close()
        with patch.object(f.stream,"MAX",4),patch.object(f.stream,"fetch_range",side_effect=[b"abcd",b"ef"]):
            sink=Sink();f.pump("unused",sink,6);self.assertEqual(sink.result,b"abcdef")
        with patch.object(f.stream,"fetch_range",return_value=b"x"), self.assertRaises(RuntimeError):
            f.pump("unused",Sink(),6)

    def test_service_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"meta_view";payload=b"{}"
            header=f.stream.header([("meta",65536,2,hashlib.sha256(payload).digest())],65538)
            p.write_bytes(b"KMeta1 direct1 1 plan map logical.basalt\n"+header+payload)
            meta=dict(abi="direct1",gen="1",socket="s",map_path="map",map_sha256="map",
                      meta_view_path=str(p),meta_view_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                      source_sha256="plan",logical_model="logical.basalt")
            env={};cmd=f.service(dict(port=18090,proj_edit="edit",expert_profile="profile"),meta,"cold",env)
            with patch.dict(os.environ,env):
                self.assertEqual(KeeperModel(meta["logical_model"]).read("meta"),payload)
                p.write_bytes(b"bad")
                with self.assertRaises(ValueError):KeeperModel(meta["logical_model"])
            args=model_settings(build_parser(),cmd[4:])[0][0]
            self.assertEqual(args.port,18090)
            self.assertEqual(env["BASALT_NATIVE_HOT50"],"1")
            self.assertEqual(env["BASALT_SHARED_POOL_MIB"],"6144")
            self.assertEqual(cmd[cmd.index("--vram-reserve-mib")+1],"1792")
