"""Outcome-independent cardinality, label and complete image separation checks."""
import ast
import collections
import operator
from pathlib import Path

from .data import Dataset
from .runtime import ProtocolError, binding, file_hash, jsonlines, protocol, read, write


def executable_answer(family, problem):
    if family == 'arithmetic':
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) is int:
                if not 2 <= node.value <= 9: raise ProtocolError('Unexpected arithmetic operand')
                return node.value
            if not isinstance(node,ast.BinOp) or type(node.op) not in [ast.Add,ast.Sub,ast.Mult]:
                raise ProtocolError('Unexpected executable expression')
            value={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}[type(node.op)](visit(node.left),visit(node.right))
            if abs(value)>1000000: raise ProtocolError('Expression bound exceeded')
            return value
        return str(visit(ast.parse(problem,mode='eval').body))
    if family == 'ordering':
        edges=problem['edges']; successors=dict(edges)
        roots={a for a,b in edges}-{b for a,b in edges}
        if len(roots)!=1: raise ProtocolError('Non-total ordering')
        chain=[roots.pop()]
        while chain[-1] in successors:
            chain.append(successors[chain[-1]])
            if len(chain)>6: raise ProtocolError('Ordering cycle')
        if len(chain)!=6 or len(set(chain))!=6: raise ProtocolError('Non-total ordering')
        return chain[problem['position']-1]
    if family != 'tracking': raise ProtocolError('Unknown executable family')
    state=dict(problem['initial'])
    for obj,place in problem['events']:state[obj]=place
    return state[problem['query']]


def audit_data(root,modality):
    root=Path(root); cfg,_=protocol(root); dataset=Dataset(root,modality)
    levels=cfg['language']['difficulty_grid_operations'] if modality=='language' else [None]
    count=4992 if modality=='language' else 1408
    if len(dataset.tasks)!=count:raise ProtocolError('Incomplete full dataset')
    strata=collections.defaultdict(list)
    for task in dataset.tasks:
        strata[(task.phase,task.level,task.episode)].append(dataset.gold._labels[task.identity])
    for key,labels in strata.items():
        counts=collections.Counter(labels)
        if len(counts)!=(4 if modality=='language' else 2) or len(set(counts.values()))!=1:
            raise ProtocolError('Unbalanced answer positions: '+str(key))
    for level in levels:
        if len(dataset.select('producer_evolution',level))!=512:raise ProtocolError('Source size')
        source={t.family for t in dataset.select('producer_evolution',level)}
        support,query=dataset.development(level)
        if {t.identity for t in support}&{t.identity for t in query}:raise ProtocolError('Development overlap')
        for group in ['same_family','new_family']:
            for ep in range(8):
                support,query=dataset.episode(group,ep,level)
                families={t.family for t in support+query}
                if group=='new_family' and source&families:raise ProtocolError('New family occurs in source')
                if group=='same_family' and not families<=source:raise ProtocolError('Wrong same-family episode')
    extras={}
    if modality=='language':
        original=jsonlines(Path(cfg['amendment']['v1_root'])/'prepared/language/public_inputs.jsonl')
        overlap={r['identity']for r in original}&{t.identity for t in dataset.tasks}
        if overlap:raise ProtocolError('New language data overlaps original public tasks')
        gold=jsonlines(root/'source_assets/language/evaluator_gold.jsonl')
        public={t.identity:t for t in dataset.tasks}
        for row in gold:
            task=public[row['identity']]
            answer=executable_answer(task.family,row['executable_problem'])
            if answer!=row['answer'] or task.choices[row['target']]!=answer:raise ProtocolError('Executable answer disagrees')
            if task.family=='arithmetic':
                operations=sum(isinstance(n,ast.BinOp)for n in ast.walk(ast.parse(row['executable_problem'],mode='eval')))
                if operations!=task.level:raise ProtocolError('Arithmetic level mismatch')
        extras={'v1_identity_overlap':0,'independently_recomputed_labels':len(gold)}
    else:
        from .assets import download_image
        # Recompute both byte and perceptual hashes from the actual immutable bytes.
        images=[]
        for task in dataset.tasks:
            item={'image':Path(task.image).name,'image_link':''}
            images.append(download_image(item,Path(task.image).parent))
        for i,a in enumerate(images):
            for b in images[:i]:
                if a['sha256']==b['sha256'] or (int(a['phash'],16)^int(b['phash'],16)).bit_count()<=4:
                    raise ProtocolError('Exact or near duplicate image in full cohort')
        if len({t.image for t in dataset.tasks})!=1408:raise ProtocolError('Repeated image')
        extras={'all_image_pairs_checked':len(images)*(len(images)-1)//2,'image_conflicts':0,
                'includes_within_phase_and_development_support_query':True}
    result={'status':'passed','binding':binding(root,'audit_data',modality=modality,data_sha256=dataset.sha),
            'rows':count,'partitions':len(strata),'protected_predictions':0,**extras}
    write(root/'validation'/('data_'+modality+'.json'),result)
    return result
