"""Create missing GitHub guardrails with an authorized administrator's gh CLI."""
import argparse,json,subprocess,sys
from rap import RULES
def api(path,body=None):
    args=['gh','api','repos/'+RULES['repository']+path]
    if body: args+=['--method','POST','--input','-']
    return json.loads(subprocess.check_output(args,input=json.dumps(body) if body else None,text=True))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    current=api('/rulesets?per_page=100')
    for branch in ('rap/ledger','main'):
        name='RAP '+branch
        rules=[dict(type=k) for k in ['deletion','non_fast_forward']]
        if branch=='main':
            rules.extend([dict(type='pull_request',parameters=dict(required_approving_review_count=0,dismiss_stale_reviews_on_push=True,require_code_owner_review=False,require_last_push_approval=False,required_review_thread_resolution=True)),
                dict(type='required_status_checks',parameters=dict(strict_required_status_checks_policy=True,required_status_checks=[dict(context='RAP / acceptance')]))])
        desired=dict(name=name,target='branch',enforcement='active',conditions=dict(ref_name=dict(include=['refs/heads/'+branch],exclude=[])),rules=rules)
        match=next((s for s in current if s['name']==name),None)
        if match:
            print('Existing, inspect before changing:',api('/rulesets/'+str(match['id'])))
        elif args.apply:
            if branch=='main':
                wf=api('/actions/workflows/rap-verify.yml')
                if wf['state']!='active': sys.exit('Workflow not active')
            print('Created',api('/rulesets',desired)['id'])
        else:
            print(json.dumps(desired,indent=2))
if __name__=='__main__': main()
