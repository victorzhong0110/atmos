"""RAP v1. Python 3.10+, no model endpoint or third-party runtime."""
import argparse, fnmatch, json, os, re, subprocess, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULES = json.loads((ROOT/'.rap/policy.json').read_text())
BRANCH = 'rap/ledger'
REF = 'refs/remotes/origin/' + BRANCH
TYPES = 'ASSIGN ACK CONSULT_REQUEST ADVICE CHALLENGE REVIEW_REQUEST REVIEW_RESULT CHECKPOINT BLOCKED HANDOFF CLOSE NOTE JOIN'.split()
REQUESTS = {'ASSIGN','CONSULT_REQUEST','CHALLENGE','REVIEW_REQUEST','HANDOFF'}
FIELDS = {'v','id','task','prev','kind','sender','to','body','reply','blocking','snapshot','review','contract'}
SHA = r'[0-9a-f]{40}'
ID = r'[A-Za-z0-9_-]{1,80}'

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def git(*args, **kw):
    return subprocess.check_output(['git',*args], text=True, **kw).strip()

def nonempty(x):
    return isinstance(x,str) and bool(x.strip())

def sha(x):
    return isinstance(x,str) and re.fullmatch(SHA,x)

def strings(xs):
    return isinstance(xs,list) and bool(xs) and all(nonempty(x) for x in xs)

def risk(paths):
    return sorted(k for k,patterns in RULES['risk'].items()
                  if any(fnmatch.fnmatchcase(p,g) for p in paths for g in patterns))

def snapshot(s):
    require(isinstance(s,dict) and set(s)=={'base','head','evidence','next','limits','checks','dependencies'},'snapshot keys')
    require(sha(s['base']) and sha(s['head']) and strings(s['evidence']) and nonempty(s['next']) and nonempty(s['limits']),'incomplete snapshot')
    require(isinstance(s['checks'],dict) and all(nonempty(k) and nonempty(v) for k,v in s['checks'].items()),'missing check evidence')
    require(isinstance(s['dependencies'],dict) and all(k.isdigit() and sha(v) for k,v in s['dependencies'].items()),'dependencies')

def replay(events):
    pending, findings, seen = {}, {}, {}
    last = accepted = snap = contract = None
    phase = 'NEW'
    ack = set()
    owner = None
    for e in events:
        require(isinstance(e,dict) and set(e)<=FIELDS and e.get('v')==1,'invalid envelope')
        k,a,b,i = (e[x] for x in ('kind','sender','to','id'))
        require(k in TYPES and re.fullmatch(ID,i) and re.fullmatch(ID,e['task']) and i not in seen,'id/type')
        require(e['prev']==last and (not last or seen[last]['task']==e['task']),'fork or gap')
        require(a in RULES['agents'] and b in RULES['agents'] and a!=b,'identity')
        require(nonempty(e['body']) and len(e['body'])<=4000 and len(json.dumps(e).encode())<=32768,'body/size')
        require(not re.search(r'(?i)(gh[pousr]_[a-z0-9]{20,}|github_pat_|sk-[a-z0-9_-]{18,}|-----BEGIN .*PRIVATE KEY|authorization: *bearer )',json.dumps(e)),'possible credential')
        require((phase!='CLOSED' or k=='ACK') and (k=='ASSIGN')==(last is None),'invalid lifecycle')
        require(type(e.get('blocking',False)) is bool and ('blocking' not in e or k in REQUESTS),'blocking flag')
        require(('contract' in e)==(k=='ASSIGN') and ('review' in e)==(k=='REVIEW_RESULT'),'unexpected metadata')
        r=e.get('reply')
        q=pending.get(r)
        if k=='ASSIGN':
            contract=e['contract']
            require(set(contract)=={'requirements','pr'} and strings(contract['requirements']) and type(contract['pr']) is int and contract['pr']>=0,'contract')
            owner=b
            phase='ASSIGNED'
        if k=='BLOCKED':
            require(not pending,'answer pending request before replacing snapshot')
        if k=='ACK' and not q:
            require(r in seen and seen[r]['to']==a and r not in ack and seen[r]['kind'] not in REQUESTS|{'ACK','CLOSE'},'bad receipt')
            ack.add(r)
        elif k=='CHALLENGE' and not q:
            require(r in seen and seen[r]['kind'] in ('ADVICE','REVIEW_RESULT') and seen[r]['to']==a and r not in ack,'no advice')
            ack.add(r)
        elif k in ('ACK','ADVICE','REVIEW_RESULT','CHALLENGE','JOIN'):
            require(q and q['to']==a and q['sender']==b,'wrong or settled reply')
            if k=='ACK':
                require(e['task']!='onboarding' or q['kind']!='ASSIGN','use JOIN for onboarding')
                require(r not in ack,'already acknowledged')
                ack.add(r)
                if q['kind'] in ('ASSIGN','HANDOFF'):
                    del pending[r]
                    phase='EXECUTING'
            elif k=='JOIN':
                require(q['kind']=='ASSIGN' and e['task']=='onboarding','not an invitation')
                del pending[r]
                phase='EXECUTING'
            elif k=='CHALLENGE':
                del pending[r]
            elif k=='ADVICE':
                require(q['kind'] in ('CONSULT_REQUEST','CHALLENGE'),'wrong advice target')
                del pending[r]
                phase='EXECUTING'
            else:
                require(q['kind']=='REVIEW_REQUEST','not requested')
                require(q['snapshot']==snap,'stale request')
                v=e['review']
                require(set(v)=={'verdict','head','base','verified','findings','resolved','risks'} and
                        v['head']==snap['head'] and v['base']==snap['base'],'stale review')
                require(v['verdict'] in ('ACCEPTED','REVISE','NO_CONCERNS') and isinstance(v['findings'],dict),'verdict')
                require(isinstance(v['resolved'],dict) and isinstance(v['verified'],dict) and isinstance(v['risks'],list),'review fields')
                for f,proof in v['resolved'].items():
                    require(f in findings and findings[f][0]==a and nonempty(proof),'unverified resolution')
                    del findings[f]
                for f,why in v['findings'].items():
                    require(f not in findings and nonempty(why),'finding')
                    findings[f]=[a,why]
                del pending[r]
                if v['verdict']=='ACCEPTED':
                    require(not findings and not pending and a!=owner and b==owner,'unresolved work')
                    require(set(v['verified'])==set(contract['requirements']) and all(nonempty(t) for t in v['verified'].values()),'missing proof')
                    accepted=v
                    phase='ACCEPTED'
                else:
                    phase='REVISION_REQUIRED' if findings or v['verdict']=='REVISE' else 'EXECUTING'
        elif k=='NOTE' and r:
            require(r in seen,'unknown reference')
        else:
            require(not r,'unexpected reply')
        if k in ('CONSULT_REQUEST','REVIEW_REQUEST','CHECKPOINT','HANDOFF','BLOCKED','CHALLENGE'):
            snapshot(e['snapshot'])
            if k in ('CONSULT_REQUEST','CHALLENGE'):
                require(not any(m['kind']=='REVIEW_REQUEST' for m in pending.values()),'review already pending')
            if k=='REVIEW_REQUEST':
                require(a==owner and not pending,'pending requests or wrong owner')
            if k=='CHECKPOINT':
                require(a==owner and not any(x.get('blocking') or x['kind'] in ('ASSIGN','HANDOFF','REVIEW_REQUEST') for x in pending.values()),'waiting')
                phase='EXECUTING'
            if k=='HANDOFF':
                require(a==owner and not pending,'handoff')
                owner=b
                phase='ASSIGNED'
            if k=='BLOCKED':
                phase='BLOCKED'
            if k in ('CONSULT_REQUEST','CHALLENGE','REVIEW_REQUEST'):
                phase='WAITING_REVIEW' if k=='REVIEW_REQUEST' else 'WAITING_ADVICE'
            snap=e['snapshot']
            accepted=None
        else:
            require('snapshot' not in e,'unexpected snapshot')
        if k in REQUESTS:
            pending[i]=e
        if k=='CLOSE':
            require(accepted and not pending and not findings and a==owner,'not accepted')
            phase='CLOSED'
        seen[i]=e
        last=i
    return dict(task=events[0]['task'],last=last,phase=phase,owner=owner,contract=contract,
                pending=pending,findings=findings,accepted=accepted,snapshot=snap)

def validate_tree(files):
    groups={}
    ids=set()
    for path,data in sorted(files.items()):
        e=json.loads(data)
        t=e['task']
        seq=groups.setdefault(t,[])
        require(path==f"tasks/{t}/{len(seq)+1:06d}-{e['id']}.json" and e['id'] not in ids,'sequence/path/duplicate')
        ids.add(e['id'])
        seq.append(e)
    return {t:replay(es) for t,es in groups.items()}

def load(ref):
    paths=git('ls-tree','-r','--name-only',ref).splitlines()
    return {p:git('show',ref+':'+p) for p in paths}

def gate(states,pr,head,base,paths,merged):
    matches=[s for s in states.values() if s['contract']['pr']==pr]
    require(pr>0 and len(matches)==1,'one contract per PR required')
    st=matches[0]
    v=st['accepted']
    require(v and (v['head'],v['base'])==(head,base),'missing or stale acceptance')
    require(set(risk(paths))<=set(v['risks']),'risk review required')
    s=st['snapshot']
    require(all(s['checks'].get(k) for k in RULES['checks']),'required check evidence missing')
    require(set(RULES.get('dependencies',{}).get(str(pr),[]))<=set(s['dependencies']),'missing declared dependency')
    require(all(merged.get(k)==val for k,val in s['dependencies'].items()),'dependency not merged at reviewed revision')

def audit(start,tip):
    """Allow only linear commits which add files to the known ledger."""
    git('merge-base','--is-ancestor',start,tip)
    span=start+'..'+tip
    require(not git('rev-list','--merges',span),'ledger merge')
    require(not git('log','--format=','--name-only','--no-renames','--diff-filter=MDT',span),'ledger history changed')

def sync():
    git('fetch','--no-tags','origin','refs/heads/'+BRANCH+':'+REF)
    tip=git('rev-parse',REF)
    audit(RULES['ledger_start'],tip)
    return tip

def publish(event):
    base=sync()
    files=load(base)
    states=validate_tree(files)
    t=event['task']
    for raw in files.values():
        old=json.loads(raw)
        if old['id']==event['id']:
            require(old==event,'duplicate id differs')
            return base
    require(event['prev']==states.get(t,{}).get('last'),'refresh inbox first')
    n=1+sum(p.startswith('tasks/'+t+'/') for p in files)
    path=f"tasks/{t}/{n:06d}-{event['id']}.json"
    files[path]=json.dumps(event,ensure_ascii=False,indent=2)+'\n'
    validate_tree(files)
    idx=git('rev-parse','--absolute-git-dir')+'/rap-'+uuid.uuid4().hex
    env=dict(os.environ,GIT_INDEX_FILE=idx)
    try:
        git('read-tree',base,env=env)
        blob=git('hash-object','-w','--stdin',input=files[path])
        git('update-index','--add','--cacheinfo','100644',blob,path,env=env)
        tree=git('write-tree',env=env)
        commit=git('commit-tree',tree,'-p',base,'-m','RAP '+event['id'])
        git('push','origin',commit+':refs/heads/'+BRANCH)
        require(git('merge-base','--is-ancestor',commit,sync())=='','delivery uncertain')
        return commit
    finally:
        Path(idx).unlink(missing_ok=True)

def inbox(files,agent):
    states=validate_tree(files)
    output=[]
    for t,s in states.items():
        todo=[v for v in s['pending'].values() if v['to']==agent]
        history=[json.loads(d) for p,d in sorted(files.items()) if p.startswith('tasks/'+t+'/')]
        read={m['reply'] for m in history if m['kind'] in ('ACK','CHALLENGE')}
        todo.extend(m for m in history if m['to']==agent and m['kind'] not in REQUESTS|{'ACK','CLOSE','CHECKPOINT'} and m['id'] not in read)
        if todo:
            output.append(dict(task=t,phase=s['phase'],last=s['last'],messages=todo))
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['inbox','status','send','validate','risk','gate','snapshot','decide'])
    p.add_argument('args',nargs='*')
    p.add_argument('--offline',action='store_true')
    ns=p.parse_args()
    args=ns.args
    if ns.cmd=='send':
        print(publish(json.load(sys.stdin)))
        return
    if ns.cmd=='decide':
        d=json.load(sys.stdin)
        tags=risk(d['paths'])
        if d['failures']>=RULES['failure_threshold']: tags.append('repeated-failure')
        tags.extend(k for k in ['direction_change','milestone','final','result_reversal','privacy'] if d.get(k))
        print(json.dumps({'blocking':bool(tags),'reasons':tags,'kind':'REVIEW_REQUEST' if d.get('final') or d.get('milestone') else 'CONSULT_REQUEST' if tags else 'OPTIONAL'}))
        return
    if ns.cmd=='risk':
        print(json.dumps(risk(args)))
        return
    if ns.cmd=='snapshot':
        print(json.dumps(dict(base=git('rev-parse',args[0]),head=git('rev-parse','HEAD'),evidence=[],checks={},dependencies={},limits='',next=''),indent=2))
        return
    files=load(REF if ns.offline else sync())
    states=validate_tree(files)
    if ns.cmd=='gate':
        d=json.load(sys.stdin)
        gate(states,**d)
        print('RAP accepted')
    elif ns.cmd=='inbox':
        require(args[0] in RULES['agents'],'unknown agent')
        print(json.dumps(inbox(files,args[0]),ensure_ascii=False,indent=2))
    else:
        print(json.dumps(states if ns.cmd=='status' else list(states),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
