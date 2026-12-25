"""Offline transport exercise using an isolated bare origin and two clones."""
import os,json,tempfile,subprocess,sys,unittest
from pathlib import Path
from rap import ROOT
from test_rap import event
class Transport(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            env=dict(os.environ,GIT_AUTHOR_NAME='test',GIT_COMMITTER_NAME='test',GIT_AUTHOR_EMAIL='test@example.invalid',GIT_COMMITTER_EMAIL='test@example.invalid')
            def run(w,*args,data=None,fail=False):
                r=subprocess.run(args,cwd=base/w,env=env,text=True,input=data,capture_output=True)
                self.assertEqual(r.returncode==0,not fail,r.stderr)
                return r.stdout
            run('.','git','init','--bare','origin')
            for w in ['a','b']: run('.','git','clone','origin',w)
            run('a','git','switch','-c','rap/ledger')
            run('a','git','commit','--allow-empty','-m','start')
            run('a','git','push','origin','rap/ledger')
            run('a','git','switch','-c','main')
            start=run('a','git','rev-parse','HEAD').strip()
            cli=[sys.executable,'-c',"import sys;sys.path.insert(0,sys.argv.pop(1));import rap;rap.RULES['ledger_start']=sys.argv.pop(1);rap.main()",str(ROOT/'.rap/tools'),start]
            def send(w,e,fail=False):
                return run(w,*cli,'send',data=json.dumps(e),fail=fail)
            e=event('ASSIGN',contract=dict(requirements=['x'],pr=0))
            head=send('a',e)
            self.assertEqual(head,send('a',e))
            self.assertEqual(json.loads(run('b',*cli,'inbox','deepseek'))[0]['last'],'e1')
            ack=dict(event('ACK',reply='e1'),sender='deepseek',to='chatgpt',prev='e1',id='e2')
            send('b',ack)
            send('a',dict(event('NOTE'),id='e3',prev='e1'),fail=True)
            send('a',dict(event('NOTE'),id='e3',prev='e2'))
            self.assertEqual(json.loads(run('b',*cli,'status'))['t']['last'],'e3')
            self.assertEqual(run('a','git','status','--porcelain'),'')
            self.assertEqual(run('a','git','branch','--show-current').strip(),'main')
            run('a','git','switch','--detach','origin/rap/ledger')
            (base/'a/tasks/t/000001-e1.json').write_text('{}')
            run('a','git','commit','-am','edit old event')
            run('a','git','push','origin','HEAD:refs/heads/rap/ledger')
            run('b',*cli,'status',fail=True)
if __name__=='__main__': unittest.main()
