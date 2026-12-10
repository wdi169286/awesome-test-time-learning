"""Source-only candidate qualification; never creates a formal admission ticket."""
from pathlib import Path
import gc

from .assets import verify_assets
from .data import Dataset
from .metrics import metrics
from .model import AnswerEngine
from .runtime import Job, binding, fingerprint, protocol, write
from .study import score_records, student_curve


def qualify(root, modality, device='cuda:0'):
    cfg,_=protocol(root)
    dataset=Dataset(root,modality)
    manifest=verify_assets(root,modality)
    bound=binding(root,'source_only_qualification',modality=modality,
                  data_sha256=dataset.sha,model_manifest_sha256=fingerprint(manifest))
    with Job(root,'qualification_'+modality,bound) as job:
        from .runtime import read
        final=job.path/'qualification.json'
        if final.exists():
            row=read(final)
            if row['job_binding']!=job.tag:
                raise RuntimeError('Qualification binding differs')
            return {k:row[k]for k in ['status','level','protected_predictions']}
        engine=AnswerEngine(manifest,cfg,modality,device)
        job.ledgers.append(engine.ledger)
        attempts=[]
        levels=cfg['language']['difficulty_grid_operations'] if modality=='language' else [None]
        for level in levels:
            key={'level':level}
            result=job.cached(key)
            if result is None:
                support,query=dataset.development(level)
                with engine.frozen():
                    before=score_records(engine.predict(query),query,dataset.gold,'development')
                    blind=(score_records(engine.predict(query,blind=True),query,dataset.gold,'development')
                           if modality=='vision' else None)
                labels=dataset.gold.get(support,'development')
                oracle=student_curve(engine,support,labels,query,dataset.gold,7101)
                baseline=metrics(before)['accuracy']
                gain=100*(oracle['curve'][-1]['metrics']['accuracy']-baseline)
                blind_accuracy=metrics(blind)['accuracy'] if blind else None
                checks={
                    'frozen_competence':cfg['admission']['minimum_frozen_accuracy']<=baseline<=cfg['admission']['maximum_frozen_accuracy'],
                    'oracle_update_gain':gain>=cfg['admission']['oracle_label_update_minimum_gain_pp'],
                    'effective_update':oracle['adapter_delta_l2']>1e-8,
                    'visual_grounding':blind_accuracy is None or 100*(baseline-blind_accuracy)>=cfg['admission']['vision_minimum_image_present_minus_blind_pp']}
                result={'level':level,'frozen_accuracy':baseline,'oracle_gain_pp':gain,
                        'image_blind_accuracy':blind_accuracy,'checks':checks,
                        'passed':all(checks.values()),'before':before,'blind':blind,
                        'oracle':oracle,'support_identities':[x.identity for x in support],
                        'query_identities':[x.identity for x in query]}
                job.save(key,result)
            attempts.append(result)
            if result['passed']:break
        passed=next((x for x in attempts if x['passed']),None)
        output={'status':'passed' if passed else 'failed','job_binding':job.tag,
                'level':passed['level'] if passed else None,'attempts':attempts,
                'protected_predictions':0,'not_a_formal_admission_ticket':True,
                'student_steps':cfg['transfer']['steps'],'lr':cfg['optimizer']['lr'],
                'cost':engine.ledger.summary()}
        write(final,output)
        return {k:output[k]for k in ['status','level','protected_predictions']}
