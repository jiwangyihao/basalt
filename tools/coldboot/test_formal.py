import hashlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import coldboot_formal as f
sys.path.insert(0,str(f.BASE))
from serve.engine.modelfile import KeeperModel
from serve.server import build_parser, model_settings

class Formal(unittest.TestCase):
    def test_legacy_cold_receipt_only_reuses_same_file_and_layout(self):
        import reuse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = {"cold_layout": "original", "layout_sha256": None}
            original = {"kind": "original"}
            reordered = {"kind": "reordered", "sha256": "new"}
            with (root / "cold.bin").open("wb") as src, (root / "cold.bin").open("rb") as same, (root / "other").open("wb") as other:
                fd = src.fileno()
                self.assertIsNone(reuse.verify_pair(root, rec, fd, same.fileno(), original))
                with self.assertRaisesRegex(ValueError, "leased layout mismatch"):
                    reuse.verify_pair(root, rec, fd, same.fileno(), reordered)
                with self.assertRaisesRegex(ValueError, "unverified leased cold identity"):
                    reuse.verify_pair(root, rec, fd, other.fileno(), reordered)
                with self.assertRaisesRegex(ValueError, "unverified leased cold identity"):
                    reuse.verify_pair(root, dict(rec, cold_identity=None), fd, same.fileno(), original)

    def test_cleanup_ownership(self):
        from unittest.mock import Mock
        for detach in (True, False):
            children = {name: Mock() for name in ("keeper", "hot", "serve")}
            for proc in children.values(): proc.poll.return_value = None
            f.terminate_owned(children, detach)
            for name, proc in children.items():
                if detach and name != "serve":
                    proc.terminate.assert_not_called()
                    proc.wait.assert_not_called()
                else:
                    proc.terminate.assert_called_once_with()
                    proc.wait.assert_called_once()
                proc.kill.assert_not_called()

    def test_active_port_refused(self):
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); sock.listen()
            with self.assertRaises(OSError): f.check_idle(sock.getsockname()[1])

    def test_admission(self):
        r=dict(sm="12.0",gpu_free=96<<30,ram_available=175<<30,disk_free=100<<30)
        f.admit(dict(cold_layout={"kind":"original"},reserve_mib=8192),r)
        for key in r:
            with self.assertRaises(RuntimeError):f.admit(dict(cold_layout={"kind":"original"},reserve_mib=8192),dict(r,**{key:0}))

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
            env={};cmd=f.service(dict(root=Path(tmp),port=18090,proj_edit="edit",expert_profile="profile"),meta,"cold",env)
            self.assertEqual(env["BASALT_KV_DIR"], str(Path(tmp)/"kv-cache"))
            with patch.dict(os.environ,env):
                self.assertEqual(KeeperModel(meta["logical_model"]).read("meta"),payload)
                p.write_bytes(b"bad")
                with self.assertRaises(ValueError):KeeperModel(meta["logical_model"])
            args=model_settings(build_parser(),cmd[4:])[0][0]
            self.assertEqual(args.port,18090)
            self.assertEqual(env["BASALT_NATIVE_HOT50"],"1")
            self.assertEqual(env["BASALT_SHARED_POOL_MIB"],"6144")
            self.assertEqual(cmd[cmd.index("--vram-reserve-mib")+1],"1792")

    def test_real_server_launch(self):
        import socket, subprocess, time, contextlib
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root=Path(tmp); sock=stack.enter_context(socket.socket(socket.AF_UNIX))
            sock.bind(str(root/"s"));sock.listen()
            with socket.socket() as port:
                port.bind(("127.0.0.1",0));number=port.getsockname()[1]
            route,_=f.stream.build_direct_route(f.direct.TABLE)
            logical=f.stream.LOGICAL;abi=f.direct.ABI
            mapping=route.mapping(abi,"1",logical).encode()
            (root/"map").write_bytes(mapping);sha=lambda b:hashlib.sha256(b).hexdigest()
            data={"meta":json.dumps({"gguf_kv":{"general.architecture":"deepseek41"}}).encode(),
                  "tokenizer/vocab.json":b"{}","tokenizer/merges.txt":b"","tokenizer/token_type.json":b"[]","vision/mmproj":b""}
            header=f.stream.header([(k,65536,len(v),hashlib.sha256(v).digest()) for k,v in data.items()],70000)
            raw=f"KMeta1 {abi} 1 {route.pin} {sha(mapping)} {logical}\n".encode()+header+b"".join(data.values())
            (root/"view").write_bytes(raw)
            meta=dict(abi=abi,gen="1",socket=str(root/"s"),map_path=str(root/"map"),map_sha256=sha(mapping),
                      meta_view_path=str(root/"view"),meta_view_sha256=sha(raw),source_sha256=route.pin,logical_model=logical)
            fds=[stack.enter_context(tempfile.TemporaryFile()).fileno() for _ in range(4)]
            for i,fd in enumerate(fds):os.write(fd,bytes([i+1]))
            env={k:v for k,v in os.environ.items() if not k.startswith("BASALT_")}
            env.update(HOME=tmp,BASALT_ENGRAM_SPLIT=":".join(map(str,fds[:3]+[f.split.N,f.split.H,1])),BASALT_ENGRAM_PREFIX=str(fds[3]))
            stub=root/"engine";stub.write_text("\n".join([
                "#!"+sys.executable,"import json,os,sys,pathlib",
                "if '--list-flags' in sys.argv: print(os.environ['FLAGS']);sys.exit()",
                "if '--version' in sys.argv: print('v1.0.0');sys.exit()",
                "fds=list(map(int,os.environ['BASALT_ENGRAM_SPLIT'].split(':')[:3]))+[int(os.environ['BASALT_ENGRAM_PREFIX'])]",
                "assert [os.pread(fd,1,0)[0] for fd in fds]==[1,2,3,4]",
                "if '--gpu-plan' in sys.argv: print(json.dumps(dict(devices='0',cards=[dict(smi=0,name='fixture')],mode='single',shares=[1])));sys.exit()",
                "assert sys.argv[1]=='--serve'",
                "pathlib.Path(__file__).with_name('seen').write_text(json.dumps(sys.argv))"]))
            stub.chmod(0o700)
            cfg=dict(root=root,port=number,proj_edit=root/"edit",expert_profile=root/"profile")
            for key in ("proj_edit","expert_profile"):cfg[key].touch()
            cmd=f.service(cfg,meta,f"/proc/self/fd/{fds[2]}",env);cmd[cmd.index("--engine-bin")+1]=str(stub)
            env["FLAGS"]=" ".join(x for x in cmd if x.startswith("--"))
            plain={k:v for k,v in env.items() if not k.startswith("BASALT_")}
            for overrides,why in [(plain,"file not found"),(dict(env,BASALT_KEEPER_GEN="2"),"invalid Keeper"),
                                  (dict(env,BASALT_KEEPER_MAP_SHA256="0"*64),"invalid Keeper"),
                                  ({k:v for k,v in env.items() if k!="BASALT_KEEPER_META_VIEW"},"invalid Keeper"),
                                  (dict(env,BASALT_KEEPER_META_SHA256="0"*64),"invalid Keeper")]:
                result=subprocess.run(cmd,cwd=f.BASE,env=overrides,pass_fds=fds,capture_output=True,text=True,timeout=10)
                self.assertEqual(result.returncode,2,result.stderr);self.assertIn(why,result.stderr)
            wrong=cmd.copy();wrong[wrong.index("--model")+1]=logical+".other"
            result=subprocess.run(wrong,cwd=f.BASE,env=env,pass_fds=fds,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,2);self.assertIn("invalid Keeper",result.stderr)
            with (root/"log").open("w") as log:
                proc=subprocess.Popen(cmd,cwd=f.BASE,env=env,pass_fds=fds,stdout=log,stderr=log)
                try:
                    until=time.monotonic()+8
                    while proc.poll() is None and not (root/"seen").exists() and time.monotonic()<until:time.sleep(.05)
                finally:
                    proc.terminate();proc.wait(timeout=5)
            self.assertTrue((root/"seen").exists(),(root/"log").read_text()[-1500:])
            args=json.loads((root/"seen").read_text())
            for key in ("--model","--ple-file","--proj-edit","--expert-profile","--ple-row-cache","--vram-reserve-mib"):
                self.assertEqual(args[args.index(key)+1],cmd[cmd.index(key)+1])
