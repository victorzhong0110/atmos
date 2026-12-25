"""Run from the trusted base branch. Never execute code from a PR or ledger."""
import os, json, subprocess, sys
import rap

def api(path):
    return json.loads(subprocess.check_output(['gh','api','repos/'+os.environ['GITHUB_REPOSITORY']+path]))

def verify(n):
    pr=api('/pulls/'+str(n))
    head,base=pr['head']['sha'],pr['base']['sha']
    def status(state):
        subprocess.run(['gh','api','--method','POST','repos/'+os.environ['GITHUB_REPOSITORY']+'/statuses/'+head,
                        '-f','state='+state,'-f','context=RAP / acceptance','-f','description=Review, dependencies and evidence: '+state],check=True)
    status('pending')
    try:
        rap.require(pr['base']['ref']=='main' and pr['state']=='open' and rap.git('rev-parse','HEAD')==base,'refresh base')
        states=rap.validate_tree(rap.load(rap.sync()))
        files=[]
        for page in range(1,31):
            batch=api(f'/pulls/{n}/files?per_page=100&page={page}')
            files.extend(batch)
            if len(batch)<100: break
        rap.require(len(files)==pr['changed_files'],'incomplete diff')
        paths=[f[k] for f in files for k in ('filename','previous_filename') if k in f]
        merged={}
        for s in states.values():
            if s['contract']['pr']==n and s['snapshot']:
                for dep in s['snapshot']['dependencies']:
                    d=api('/pulls/'+dep)
                    if d['merged'] and d['base']['ref']=='main': merged[dep]=d['head']['sha']
        rap.gate(states,n,head,base,paths,merged)
        fresh=api('/pulls/'+str(n))
        rap.require((head,base)==(fresh['head']['sha'],fresh['base']['sha']),'ref changed')
    except Exception:
        status('failure')
        raise
    status('success')

if __name__=='__main__':
    n=int(sys.argv[1])
    rap.require(n>0,'PR number')
    verify(n)
