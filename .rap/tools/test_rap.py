import json, unittest, copy
import rap

def event(kind,**kw):
    return dict(v=1,id='e1',prev=None,task='t',kind=kind,sender='chatgpt',to='deepseek',body='proof',**kw)

def add(es,k,reverse=False,**kw):
    e=event(k,**kw)
    if reverse:
        e['sender'],e['to']=e['to'],e['sender']
    e.update(prev=es[-1]['id'] if es else None,id='e'+str(len(es)+1))
    es.append(e)
    return e

def files(es):
    return {f"tasks/t/{i:06d}-{e['id']}.json":json.dumps(e) for i,e in enumerate(es,1)}

class Protocol(unittest.TestCase):
    def setUp(self):
        self.es=[]
        add(self.es,'ASSIGN',contract={'requirements':['r'],'pr':3})
        add(self.es,'ACK',True,reply='e1')
        self.s=dict(base='a'*40,head='b'*40,evidence=['run'],limits='unit only',next='verify',checks={'tests':'suite log','scope':'diff'},dependencies={})
        self.v=dict(base='a'*40,head='b'*40,verdict='ACCEPTED',verified={'r':'test'},risks=[],findings={},resolved={})
    def review(self):
        add(self.es,'REVIEW_REQUEST',True,snapshot=self.s)
        add(self.es,'REVIEW_RESULT',reply=self.es[-1]['id'],review=self.v)
        return rap.validate_tree(files(self.es))
    def test_flow(self):
        states=self.review()
        rap.gate(states,3,'b'*40,'a'*40,[],{})
        add(self.es,'CLOSE',True)
        self.assertEqual(rap.replay(self.es)['phase'],'CLOSED')
    def test_stale(self):
        st=self.review()
        for h,b in [('c','a'),('b','d')]:
            with self.assertRaises(ValueError): rap.gate(st,3,h*40,b*40,[],{})
    def test_evidence(self):
        self.v['verified']={}
        with self.assertRaises(ValueError): self.review()
    def test_risk(self):
        with self.assertRaises(ValueError): rap.gate(self.review(),3,'b'*40,'a'*40,['AGENTS.md'],{})
    def test_dependency(self):
        self.s['dependencies']={'1':'d'*40}
        with self.assertRaises(ValueError): rap.gate(self.review(),3,'b'*40,'a'*40,[],{})
    def test_dispute(self):
        add(self.es,'CONSULT_REQUEST',True,snapshot=self.s,blocking=True)
        add(self.es,'ADVICE',reply='e3')
        add(self.es,'CHALLENGE',True,reply='e4',snapshot=self.s)
        add(self.es,'ADVICE',reply='e5')
        self.assertFalse(rap.replay(self.es)['pending'])
    def test_wait(self):
        add(self.es,'CONSULT_REQUEST',True,snapshot=self.s,blocking=True)
        add(self.es,'CHECKPOINT',True,snapshot=self.s)
        with self.assertRaises(ValueError): rap.replay(self.es)
    def test_receipt(self):
        add(self.es,'NOTE')
        add(self.es,'NOTE')
        self.assertEqual(len(rap.inbox(files(self.es),'deepseek')[0]['messages']),2)
        add(self.es,'ACK',True,reply='e3')
        self.assertEqual(len(rap.inbox(files(self.es),'deepseek')[0]['messages']),1)
        add(self.es,'ACK',True,reply='e3')
        with self.assertRaises(ValueError): rap.replay(self.es)
    def test_findings(self):
        self.v['findings']={'f':'bug'}
        with self.assertRaises(ValueError): self.review()
    def test_revision(self):
        self.v['verdict']='REVISE'
        self.v['findings']={'f':'bug'}
        self.review()
        self.v=dict(self.v,verdict='ACCEPTED',findings={},resolved={'f':'test'})
        self.assertEqual(self.review()['t']['phase'],'ACCEPTED')
    def test_fork(self):
        self.es[1]['prev']='other'
        with self.assertRaises(ValueError): rap.replay(self.es)
    def test_secret(self):
        self.es[1]['body']='ghp_'+'a'*30
        with self.assertRaises(ValueError): rap.replay(self.es)
    def test_wrong_actor(self):
        add(self.es,'REVIEW_REQUEST',snapshot=self.s)
        with self.assertRaises(ValueError): rap.replay(self.es)
    def test_handoff(self):
        add(self.es,'HANDOFF',True,snapshot=self.s)
        add(self.es,'ACK',reply='e3')
        self.assertEqual(rap.replay(self.es)['owner'],'chatgpt')
    def test_no_self(self):
        self.es[0]['to']='chatgpt'
        with self.assertRaises(ValueError): rap.replay(self.es)
if __name__=='__main__': unittest.main()
