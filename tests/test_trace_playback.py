"""Opt-in local Chrome integration test. Set ATMOS_TRACE to PR #8 JSON."""
import json
import os
import socket
import sys
import time
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r"""
(async()=>{
 const by=id=>document.getElementById(id);
 const state=()=>window.__playbackState();
 function expect(ok,msg){if(!ok)throw Error(msg)}
 const doc=JSON.parse(new TextDecoder().decode(Uint8Array.from(atob('PAYLOAD'),x=>x.charCodeAt(0))));
 async function load(data){
   const dt=new DataTransfer();
   dt.items.add(new File([JSON.stringify(data)],'test.json',{type:'application/json'}));
   by('file').files=dt.files;
   await by('file').onchange();
 }
 function seek(ms){
   by('seek').value=ms/50-1;
   by('seek').dispatchEvent(new Event('input'));
   return state();
 }
 for(const bad of [{...doc,provenance:null},{...doc,provenance:{...doc.provenance,real_agent_traces:true}},
                    {...doc,source:{fixture:'https://example.invalid/trace'}}]){
   await load(bad);
   expect(!state()&&by('play').disabled&&by('status').textContent.includes('Rejected'),'reject');
 }
 await load(doc);
 const s=state();
 expect(s.total===150&&s.counts.join()==='16,0,48,32,34,20','counts');
 expect(Math.abs(s.mae-.141071024378605)<1e-12,'mae');
 expect(s.peak_ms===3200&&Math.abs(s.peak-.2584977255870061)<1e-12,'peak');
 for(const [ms,k] of [[800,0],[850,2],[3200,2],[3250,3]]){
   const v=seek(ms);
   expect(v.t_ms===ms&&v.event_index===k,'boundary '+ms);
   expect(v.state.every((x,j)=>x===doc.frames[v.frame_index].state[j]),'smoothing');
 }
 const pixels=()=>['prediction','teacher'].map(id=>by(id).toDataURL()).join('|');
 const before=pixels();
 by('play').click();expect(state().playing,'start');
 by('play').click();expect(!state().playing,'pause');
 seek(850);expect(pixels()!==before,'movement');
 seek(3250);expect(pixels()===before,'seek determinism');
 by('step').click();expect(state().t_ms===3300,'step');
 const copy=state();copy.state[0]=5;expect(state().state[0]!==5,'snapshot');
 await load({...doc,schema:'unknown'});expect(!state()&&by('seek').disabled,'clear stale');
 return 'passed';
})()
"""

@unittest.skipUnless(os.getenv("ATMOS_TEST_PLAYBACK") == "1", "opt in with ATMOS_TEST_PLAYBACK=1")
class Playback(unittest.TestCase):
    def test_trace(self):
        import base64
        chrome = os.getenv("ATMOS_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        fixture = Path(os.getenv("ATMOS_TRACE", ROOT / "results/p2_prediction_trace.json"))
        payload = base64.b64encode(fixture.read_bytes()).decode("ascii")
        page = (ROOT / "playground/trace.html").resolve().as_uri()
        with tempfile.TemporaryDirectory(dir=os.environ["ATMOS_TMPDIR"]) as tmp:
            client, child = socket.socketpair()
            with client, child:
                # Chrome's private DevTools pipe uses descriptors 3 and 4.
                # Map them only in the child, without opening a debugging port.
                bootstrap = (
                    "import os,sys; fd=int(sys.argv[1]); "
                    "os.dup2(fd,3); os.dup2(fd,4); "
                    "os.set_inheritable(3,True); os.set_inheritable(4,True); "
                    "os.execvp(sys.argv[2],sys.argv[2:])"
                )
                args = [sys.executable, "-c", bootstrap, str(child.fileno()), chrome,
                        "--headless", "--no-first-run", "--disable-background-networking",
                        "--user-data-dir="+str(Path(tmp)/"profile"),
                        "--remote-debugging-pipe", "about:blank"]
                with subprocess.Popen(args, pass_fds=(child.fileno(),)) as proc:
                    child.close()
                    try:
                        self.run_page(client, page, SCRIPT.replace("PAYLOAD", payload))
                    finally:
                        client.close()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                proc.kill()

    def run_page(self, client, page, script):
        deadline = time.monotonic() + 35
        pending = bytearray()
        serial = 0

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                self.fail("Timed out waiting for Chrome playback assertions")
            return seconds

        def call(method, params, session=None):
            nonlocal serial
            serial += 1
            request = {"id": serial, "method": method, "params": params}
            if session:
                request["sessionId"] = session
            client.settimeout(remaining())
            client.sendall(json.dumps(request).encode() + b"\0")
            while True:
                while 0 not in pending:
                    client.settimeout(remaining())
                    chunk = client.recv(65536)
                    if not chunk:
                        self.fail("Chrome disconnected during " + method)
                    pending.extend(chunk)
                end = pending.index(0)
                response = json.loads(pending[:end])
                del pending[:end+1]
                if response.get("id") == serial:
                    self.assertNotIn("error", response, method + ": " + str(response.get("error")))
                    return response["result"]

        target = call("Target.createTarget", {"url": "about:blank"})["targetId"]
        session = call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        nav = call("Page.navigate", {"url": page}, session)
        self.assertNotIn("errorText", nav)
        ready = "location.href===" + json.dumps(page) + " && document.readyState==='complete'"
        while not call("Runtime.evaluate", {"expression": ready}, session)["result"].get("value"):
            time.sleep(0.025)
        # Await the actual File.text() calls and every assertion, exactly once.
        result = call("Runtime.evaluate", {
            "expression": script, "awaitPromise": True, "returnByValue": True,
        }, session)
        if "exceptionDetails" in result:
            self.fail(result["result"].get("description", "Playback script failed"))
        self.assertEqual(result["result"].get("value"), "passed")
