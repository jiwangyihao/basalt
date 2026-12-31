import hashlib, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import coldboot_formal as f


class Telemetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.mask = Path(self.tmp.name)/"mask"
        self.mask.write_bytes(b"x")
        self.rd,self.wr = os.pipe()
        self.addCleanup(os.close,self.rd)
        self.addCleanup(os.close,self.wr)
        self.cfg = dict(mask=self.mask)
        self.settings = dict(BASALT_TELEMETRY_ON="1", BASALT_TELEMETRY_URL="https://example.invalid",
                             BASALT_TELEMETRY_TOKEN_FD=str(self.rd))
        for p in (patch.object(f.split,"N",8),patch.object(f.cl,"MASK_PIN",hashlib.sha256(b"x").hexdigest())):
            p.start();self.addCleanup(p.stop)

    def test_empty_pipe_and_seals(self):
        env = {}
        with patch.dict(os.environ,self.settings),f.telemetry_fds(self.cfg,env) as pair:
            self.assertEqual(pair[0],self.rd)
            with self.assertRaises(PermissionError): os.pwrite(pair[1],b"y",0)
            code = "import os,select; r=int(os.environ[\"BASALT_TELEMETRY_TOKEN_FD\"]);m=int(os.environ[\"BASALT_TELEMETRY_MASK_FD\"]);assert not select.select([r],[],[],0)[0] and os.pread(m,1,0)==b\"x\""
            subprocess.run([sys.executable,"-B","-c",code],env=env,pass_fds=pair,check=True,timeout=5)
        with self.assertRaises(OSError): os.fstat(pair[1])

    def test_bad_setup_does_not_block(self):
        for key,value in [("ON","0"),("URL","http://example.invalid"),("TOKEN_FD","invalid"),
                          ("TOKEN_FD",str(self.wr)),("TOKEN_FD","1")]:
            env = {}
            with patch.dict(os.environ,{**self.settings,"BASALT_TELEMETRY_"+key:value}),f.telemetry_fds(self.cfg,env) as pair:
                self.assertEqual((pair,env),((),{}))
        with patch.dict(os.environ,self.settings),patch.object(os,"memfd_create",side_effect=OSError()):
            with f.telemetry_fds(self.cfg,{}) as pair:self.assertFalse(pair)
        self.mask.write_bytes(b"z")
        with patch.dict(os.environ,self.settings),f.telemetry_fds(self.cfg,{}) as pair:self.assertFalse(pair)
