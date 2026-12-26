"""Opt-in local Chrome integration test. Set ATMOS_TRACE to PR #8 JSON."""
import os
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
 document.body.dataset.test='passed';
})().catch(e=>document.body.dataset.failure=String(e));
"""

@unittest.skipUnless(os.getenv("ATMOS_TEST_PLAYBACK") == "1", "opt in with ATMOS_TEST_PLAYBACK=1")
class Playback(unittest.TestCase):
    def test_trace(self):
        import base64
        chrome = os.getenv("ATMOS_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        fixture = Path(os.getenv("ATMOS_TRACE", ROOT / "results/p2_prediction_trace.json"))
        payload = base64.b64encode(fixture.read_bytes()).decode("ascii")
        source = (ROOT / "playground/trace.html").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=os.environ["ATMOS_TMPDIR"]) as tmp:
            page = Path(tmp) / "check.html"
            page.write_text(source.replace("</html>", "<script>"+SCRIPT.replace("PAYLOAD",payload)+"</script></html>"), encoding="utf-8")
            proc = subprocess.run([chrome,"--headless","--no-first-run","--disable-background-networking",
                "--user-data-dir="+str(Path(tmp)/"profile"),"--virtual-time-budget=4000",
                "--dump-dom",page.resolve().as_uri()],check=True,timeout=35,capture_output=True)
            body = proc.stdout.decode().split("<body",1)[-1].split(">",1)[0]
            self.assertIn('data-test="passed"', body)
