"""Fixed-action regression for the PPO-22 deadlock; no RL model or training."""
import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from nchu_control import baseline_action
from nchu_demand import ROOT
from nchu_quality import QUALITY_FIELDS, quality_errors
from nchu_safety_validation import run, verify_route_reference
from nchu_scenario import network, verify_crossings


class SafetyRegressionTests(unittest.TestCase):
    def test_recorded_dqn11_west_crossing_opposing_pedestrians_clear_without_jam(self):
        from nchu_simulation_options import WALKINGAREA_DETAIL, pedestrian_options
        self.assertEqual(WALKINGAREA_DETAIL,20)
        self.assertEqual(pedestrian_options(),['--pedestrian.striping.walkingarea-detail','20'])
        with TemporaryDirectory() as temporary:
            out=Path(temporary)/'recorded-dqn'
            result=run(ROOT/'data/nchu/regressions/dqn11-evening-1110003',out,trace=True)
            self.assertTrue(result['valid'],result['validation_errors'])
            self.assertEqual(result['pedestrian_walkingarea_detail'],20)
            self.assertEqual((result['vehicle_arrivals'],result['pedestrian_arrivals']),(378,112))
            self.assertTrue(result['route_reference']['verified'])
            self.assertEqual(verify_crossings(out),112)
            self.assertFalse(result['training_performed'])

    def test_observation_choice_does_not_change_safety_physics(self):
        from nchu_env import GateEnv
        fixture=ROOT/'data/nchu/regressions/ppo22-evening-1220001'
        traces=[]
        for version,size in (('legacy_v1',19),('research_v1',65)):
            env=GateEnv(fixture/'counts.csv',observation_version=version,
                        pedestrian_directions=fixture/'pedestrian_directions.json')
            try:
                observation,_=env.reset(seed=77)
                self.assertEqual(observation.shape,(size,))
                states=[]
                for index in range(40):
                    env.step(index%2)
                    states.append((env.actual_state,env.signal.phase,env.time))
                traces.append(states)
            finally:
                env.close()
        self.assertEqual(traces[0],traces[1])

    def test_parking_brake_override_is_released_after_leaving_approach(self):
        from nchu_parking import apply_parking_gate
        conn=Mock()
        conn.vehicle.getIDList.return_value=['parking_bike']
        conn.vehicle.getRoadID.return_value='P_in'
        conn.vehicle.getRoute.return_value=['P_in','E_out']
        conn.vehicle.getLaneID.return_value='P_in_1'
        conn.vehicle.getLanePosition.return_value=25
        conn.lane.getLength.return_value=30
        conn.edge.getLastStepVehicleIDs.return_value=['parking_bike']
        with patch('nchu_parking.reference_green',return_value=False):
            self.assertEqual(apply_parking_gate(conn),1)
            conn.vehicle.setSpeed.assert_called_with('parking_bike',0)
        conn.vehicle.setSpeed.reset_mock()
        conn.edge.getLastStepVehicleIDs.return_value=[]
        conn.vehicle.getRoadID.return_value=':gate_parking'
        self.assertEqual(apply_parking_gate(conn),0)
        conn.vehicle.setSpeed.assert_called_once_with('parking_bike',-1)
        conn.vehicle.setSpeed.reset_mock()
        apply_parking_gate(conn)
        conn.vehicle.setSpeed.assert_not_called()

    def test_recorded_ppo22_requests_finish_without_collision_teleport_or_pedestrian_jam(self):
        with TemporaryDirectory() as temporary:
            out=Path(temporary)/'recorded'
            result=run(ROOT/'data/nchu/regressions/ppo22-evening-1220001',out,trace=True)
            self.assertTrue(result['valid'],result['validation_errors'])
            self.assertEqual((result['vehicle_arrivals'],result['pedestrian_arrivals']),(378,112))
            self.assertTrue(result['route_reference']['verified'])
            self.assertEqual(verify_crossings(out),112)
            self.assertFalse(result['training_performed'])

    def test_route_reference_tolerates_only_endpoint_rounding(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            reference=root/'reference.xml'
            reference.write_text('<routes><person id="p" depart="7" departPos="234.77"><walk edges="N_in c N_out" arrivalPos="4"/></person></routes>')
            actual=root/'actual.xml'
            actual.write_text(reference.read_text().replace('234.77','234.76'))
            self.assertTrue(verify_route_reference(actual,reference)['verified'])
            actual.write_text(reference.read_text().replace('234.77','234.75'))
            self.assertTrue(verify_route_reference(actual,reference)['verified'])
            for before,after in (('234.77','234.70'),('depart="7"','depart="8"'),('N_in c N_out','N_out c N_in')):
                actual.write_text(reference.read_text().replace(before,after))
                with self.assertRaisesRegex(ValueError,'Route'):
                    verify_route_reference(actual,reference)

    def test_main_gap_acceptance_is_at_approach_without_removing_internal_lanes(self):
        with TemporaryDirectory() as temporary:
            out=Path(temporary)
            network(out)
            connections=ET.parse(out/'connections.xml').findall('connection')
            main=[c for c in connections if c.get('from')!='P_in']
            self.assertTrue(main)
            self.assertTrue(all(c.get('contPos')=='0' for c in main))
            parking=[c for c in connections if c.get('from')=='P_in']
            self.assertTrue(all(c.get('uncontrolled')=='true' and c.get('contPos') is None for c in parking))
            net=ET.parse(out/'gate.net.xml')
            self.assertTrue(net.findall("edge[@function='internal']"))
            self.assertEqual(len(net.findall("edge[@function='crossing']")),5)
            gate=net.find("junction[@id='gate']")
            self.assertTrue(any('1' in r.get('foes') for r in gate.findall('request')))

    def test_shared_quality_rejects_jams_and_missing_measurements(self):
        clean=dict.fromkeys(QUALITY_FIELDS,0)
        self.assertEqual(quality_errors(clean),[])
        self.assertTrue(quality_errors({**clean,'jammed_pedestrians':1}))
        self.assertTrue(quality_errors({k:v for k,v in clean.items() if k!='collisions'}))

    def test_parking_demand_and_controller_implementation_are_shared(self):
        import nchu_baselines, nchu_research_run, nchu_m4_results
        for module in (nchu_baselines,nchu_research_run,nchu_m4_results):
            self.assertIs(module.baseline_action,baseline_action)
        conn=Mock()
        conn.edge.getLastStepVehicleIDs.return_value=['p1','p2']
        conn.vehicle.getSpeed.return_value=0
        conn.vehicle.getRoute.return_value=['P_in','E_out']
        env=SimpleNamespace(signal=SimpleNamespace(phase=0,elapsed=20,arms=[set('EW'),set('NS')]),
            research=SimpleNamespace(snapshot={a:{'queue':int(a=='N')} for a in 'NESW'}),conn=conn)
        self.assertEqual(baseline_action(env,'fixed'),1)
        self.assertEqual(baseline_action(env,'actuated'),0)
        conn.vehicle.getRoute.return_value=['P_in','N_out']
        self.assertEqual(baseline_action(env,'actuated'),1)


class VersionGuardTests(unittest.TestCase):
    def test_wrong_simulator_or_binding_version_is_rejected(self):
        import check_environment as check
        with TemporaryDirectory() as temporary:
            (Path(temporary)/'tools').mkdir()
            for wrong in ('netconvert','traci'):
                def banner(command,**kwargs):
                    return 'Eclipse SUMO '+('1.18.0' if command[0]==wrong else '1.29.0')
                def package_version(package):
                    return '1.18.0' if package==wrong else '1.29.0'
                with self.subTest(wrong=wrong), contextlib.redirect_stdout(io.StringIO()), \
                     patch.dict(check.os.environ,{'SUMO_HOME':temporary}), \
                     patch.object(check.shutil,'which',return_value='installed'), \
                     patch.object(check.subprocess,'check_output',side_effect=banner), \
                     patch.object(check,'version',side_effect=package_version):
                    with self.assertRaisesRegex(SystemExit,wrong+' version must be 1.29.0'):
                        check.main('1.29.0')


if __name__=='__main__':
    unittest.main()
