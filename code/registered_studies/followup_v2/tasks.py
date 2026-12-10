"""Frozen executable LLM task rosters. Generates data, never calls a model.

Gold is written separately from public inputs. Formal producer/trainer APIs must
accept public inputs only; the evaluator alone receives the protected gold path.
"""
from pathlib import Path
import argparse,ast,hashlib,json,random

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def arithmetic(rng,operations):
    expression=str(rng.randint(2,9))
    for _ in range(operations):
        expression='('+expression+' '+rng.choice(['+','-','*'])+' '+str(rng.randint(2,9))+')'
    # Independent AST evaluation; never execute a generated program string.
    def evaluate(node):
        if isinstance(node,ast.Constant) and type(node.value) is int:return node.value
        assert isinstance(node,ast.BinOp)
        a,b=evaluate(node.left),evaluate(node.right)
        assert abs(a)<=1000000 and abs(b)<=1000000
        if isinstance(node.op,ast.Add):v=a+b
        elif isinstance(node.op,ast.Sub):v=a-b
        else:assert isinstance(node.op,ast.Mult);v=a*b
        assert abs(v)<=1000000
        return v
    answer=evaluate(ast.parse(expression,mode='eval').body)
    distractors=rng.sample([answer+x for x in [-9,-7,-5,-3,-2,-1,1,2,3,5,7,9]],3)
    return dict(family='arithmetic',problem=expression,prompt='Compute the integer value of '+expression+'.',answer=str(answer),distractors=list(map(str,distractors)))

def ordering(rng):
    names=['Ari','Bo','Cy','Dee','Eli','Fay'];order=rng.sample(names,6)
    edges=list(zip(order[:-1],order[1:]));rng.shuffle(edges)
    position=rng.randint(1,6)
    # Derive answer by topological ordering of the emitted facts.
    emitted=dict(edges);roots=set(names)-{b for _,b in edges};assert len(roots)==1
    reconstructed=[roots.pop()]
    while reconstructed[-1] in emitted:reconstructed.append(emitted[reconstructed[-1]])
    assert len(reconstructed)==6
    answer=reconstructed[position-1]
    facts=' '.join(a+' is before '+b+'.' for a,b in edges)
    return dict(family='ordering',problem=dict(edges=sorted(edges),position=position),prompt=facts+' The order is strict and total. Which person is in position '+str(position)+' from the front?',answer=answer,distractors=rng.sample([x for x in names if x!=answer],3))

def tracking(rng):
    objects=['coin','key','ring'];locations=['box','drawer','basket','cabinet','shelf','desk']
    initial={o:rng.choice(locations) for o in objects};events=[];current=dict(initial)
    for _ in range(rng.randint(6,10)):
        obj=rng.choice(objects);place=rng.choice([x for x in locations if x!=current[obj]])
        events.append([obj,place]);current[obj]=place
    queried=rng.choice(objects)
    replay=dict(initial)
    for obj,place in events:replay[obj]=place
    answer=replay[queried]
    text=' '.join('Initially the '+o+' is in the '+initial[o]+'.' for o in objects)
    text+=' '+' '.join('Move the '+o+' to the '+p+'.' for o,p in events)
    return dict(family='tracking',problem=dict(initial=initial,events=events,query=queried),prompt=text+' Where is the '+queried+' now?',answer=answer,distractors=rng.sample([x for x in locations if x!=answer],3))

def make_roster(forbidden=()):
    rng=random.Random(8401);used=set(forbidden);public=[];gold=[]
    def take(n,phase,level,episode,family):
        for i in range(n):
            while True:
                task=arithmetic(rng,level) if family=='arithmetic' else ordering(rng) if family=='ordering' else tracking(rng)
                identity=digest(dict(family=task['family'],problem=task['problem']))
                if identity not in used:used.add(identity);break
            position=i%4;choices=task['distractors'];rng.shuffle(choices);choices.insert(position,task['answer'])
            assert len(set(choices))==4 and choices[position]==task['answer']
            prompt=task['prompt']+'\n'+'\n'.join(chr(65+j)+': '+v for j,v in enumerate(choices))+'\nAnswer with exactly one letter.'
            public.append(dict(identity=identity,family=family,phase=phase,level=level,episode=episode,prompt=prompt,choices=choices))
            gold.append(dict(identity=identity,target=position,answer=task['answer'],executable_problem=task['problem']))
    for level in [2,3,4]:
        take(512,'producer_evolution',level,None,'arithmetic')
        take(128,'development',level,None,'arithmetic')
        for episode in range(8):
            take(32,'same_family_support',level,episode,'arithmetic');take(64,'same_family_query',level,episode,'arithmetic')
    for episode in range(8):
        family='ordering' if episode<4 else 'tracking'
        take(32,'new_family_support',None,episode,family);take(64,'new_family_query',None,episode,family)
    assert len(public)==4992 and len({r['identity']for r in public})==4992
    return public,gold

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--exclude-public',type=Path,required=True);a=parser.parse_args()
    forbidden={json.loads(line)['identity'] for line in a.exclude_public.read_text().splitlines() if line.strip()}
    assert len(forbidden)==4992,'Expected the entire original public roster'
    public,gold=make_roster(forbidden);a.output.mkdir(parents=True,exist_ok=True)
    files={}
    for name,rows in [('public_inputs.jsonl',public),('evaluator_gold.jsonl',gold)]:
        payload=''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows).encode()
        p=a.output/name
        if p.exists():assert p.read_bytes()==payload,'Immutable roster differs; use a new protocol version'
        else:p.write_bytes(payload)
        files[name]=hashlib.sha256(payload).hexdigest()
    report=dict(status='executable_roster_frozen_no_model_calls',rows=len(public),unique_problem_ids=len(public),files=files,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),formal_predictions=0,
        excluded_roster_sha256=hashlib.sha256(a.exclude_public.read_bytes()).hexdigest(),excluded_identities=len(forbidden),data_seed=8401)
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=='__main__':main()
