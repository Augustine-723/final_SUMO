"""Replay recorded policy requests without loading or training an RL model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from xml.etree import ElementTree as ET

from nchu_control import baseline_action
from nchu_env import GateEnv
from nchu_quality import quality_errors

ACCEPTANCE_CASES = [('recorded',1220001), ('recorded',42), ('recorded',101),
                    ('fixed',1220001), ('actuated',1220001), ('replay',1220001),
                    ('alternate',101), ('random',101), ('hold_ew',42), ('hold_ns',42)]


def verify_route_reference(actual, reference, position_tolerance_m=0.02):
    """Compare all demand events, allowing only centimetric endpoint rounding.

    netconvert builds on Windows/Linux may round lane-derived pedestrian
    endpoints differently. Departures, IDs, types, routes and directions must
    still be identical; a platform-specific XML byte hash cannot express this.
    """
    differences=[]
    def compare(a,b,path):
        if a.tag!=b.tag or set(a.attrib)!=set(b.attrib) or len(a)!=len(b):
            raise ValueError(f'Route structure differs at {path}')
        for key,value in a.attrib.items():
            expected=b.get(key)
            if key in ('departPos','arrivalPos'):
                delta=abs(float(value)-float(expected))
                if not math.isfinite(delta) or delta>position_tolerance_m+1e-9:
                    raise ValueError(f'Route position differs at {path}/{key}: {value} vs {expected}')
                if delta:
                    differences.append(delta)
            elif value!=expected:
                raise ValueError(f'Route event differs at {path}/{key}: {value} vs {expected}')
        for index,(aa,bb) in enumerate(zip(a,b)):
            compare(aa,bb,f'{path}/{index}:{aa.tag}')
    compare(ET.parse(actual).getroot(),ET.parse(reference).getroot(),'routes')
    return {'verified':True,'position_tolerance_m':position_tolerance_m,
            'rounded_endpoints':len(differences),'maximum_endpoint_delta_m':max(differences,default=0)}


def run(fixture, out, *, controller='recorded', seed=None, layout=None, trace=False):
    fixture, out = Path(fixture), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    record = json.loads((fixture/'actions.json').read_text(encoding='utf-8'))
    if len(record['actions']) != record['horizon_s']//record['decision_interval_s'] or any(type(a) is not int or a not in (0,1) for a in record['actions']):
        raise ValueError('Recorded requests must cover the complete finite horizon')
    for name, expected in record['input_sha256'].items():
        if hashlib.sha256((fixture/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Fixture input changed: {name}')
    seed = record['traffic_seed'] if seed is None else seed
    options = {'reward_profile':'balanced_wait', 'observation_version':'research_v1',
               'pedestrian_directions':fixture/'pedestrian_directions.json',
               'record_trace':trace, 'layout':layout}
    options['signal_plan' if controller=='replay' else 'pedestrian_plan'] = fixture/'signal_plan.json'
    env = GateEnv(fixture/'counts.csv', **options)
    rng = random.Random(seed)
    try:
        env.reset(seed=seed)
        reference_check=(verify_route_reference(env.directory/'gate.rou.xml',fixture/'reference.rou.xml')
                         if seed==record['traffic_seed'] else None)
        for index, request in enumerate(record['actions']):
            if controller=='recorded':
                action=request
            elif controller=='random':
                action=rng.randrange(2)
            elif controller=='alternate':
                action=index%2
            elif controller in ('hold_ew','hold_ns'):
                action=int(controller=='hold_ns')
            else:
                action=baseline_action(env,controller)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        if not (terminated or truncated):
            raise RuntimeError('Recorded requests did not reach the episode end')
        out.mkdir(parents=True,exist_ok=True)
        for path in env.directory.iterdir():
            if path.is_file():
                shutil.copy2(path,out/path.name)
        info.update(experiment_controller=controller, training_performed=False,
                    route_reference=reference_check,
                    recorded_actions_sha256=hashlib.sha256((fixture/'actions.json').read_bytes()).hexdigest())
        info['validation_errors']=quality_errors(info)
        info['valid']=not info['validation_errors']
        (out/'summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
        return info
    finally:
        env.close()


def suite(fixture, out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty suite directory')
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for controller, seed in ACCEPTANCE_CASES:
        result=run(fixture,out/f'{controller}-{seed}',controller=controller,seed=seed)
        results.append(result)
        print(json.dumps({'controller':controller,'seed':seed,'valid':result['valid']}),flush=True)
    # All controllers for the original seed must receive identical traffic and
    # the same nominal pedestrian timetable, regardless of actual interlocks.
    paired=[r for r in results if r['traffic_seed']==1220001]
    if len({(r['route_sha256'],r['seconds'],r['pedestrian_plan_sha256']) for r in paired})!=1:
        raise RuntimeError('Safety controllers received different inputs')
    report={'training_performed':False,'valid':all(r['valid'] for r in results),
            'cases':[{k:r[k] for k in ('experiment_controller','traffic_seed','valid','route_sha256','vehicle_arrivals','pedestrian_arrivals','collisions','vehicle_teleports','pedestrian_teleports','unfinished_vehicles','unfinished_pedestrians','jammed_pedestrians')} for r in results]}
    (out/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,default=Path('data/nchu/regressions/ppo22-evening-1220001'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--controller',choices=('recorded','fixed','actuated','replay','random','alternate','hold_ew','hold_ns'),default='recorded')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--layout',type=Path)
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--suite',action='store_true',help='Run the ten-case fixed-input acceptance matrix; no RL dependencies or training')
    args=parser.parse_args()
    if args.suite:
        if args.layout or args.seed is not None or args.controller!='recorded' or args.trace:
            parser.error('--suite uses its own recorded cases; do not combine overrides')
        raise SystemExit(0 if suite(args.fixture,args.out)['valid'] else 1)
    result=run(args.fixture,args.out,controller=args.controller,seed=args.seed,layout=args.layout,trace=args.trace)
    print(json.dumps({k:result[k] for k in ('experiment_controller','valid','vehicle_arrivals','pedestrian_arrivals','collisions','vehicle_teleports','jammed_pedestrians')}))
    raise SystemExit(0 if result['valid'] else 1)
