"""Focus on positive evidence and protections for retrospective filtering."""
import unittest
import numpy as np

from retrospective_participants import (evidence_reason, episodes, reliable_play,
    corroborated_special_history, continuation_veto, apply, protected_role)


def row(i, xy=(0,-30), role='player', team='team_1', status='provisional', track='a'):
    return dict(i=i,key=f'{track}-{i}',track=track,xy=np.array(xy),role=role,team=team,
                status=status,membership='active',raw={'keeper_confidence':'unknown'},yellow=False,
                lab=np.array([20.,3.,-20.]),display=list(xy),analytics_eligible=True,
                participant_reason='baseline',participant_confidence='tentative_estimate')


def stationary_profile():
    return dict(geometry=40,observations=40,observed_seconds=3.5,duration=8.,kit_fraction=1.,
                turf_samples=40,nongrass_fraction=0.,outside_fraction=0.,accepted_outside=0,
                group_samples=40,group_q20=16.,group_far_gap=5.,xspan=.4,yspan=.6,
                motion_samples=30,motion_median=.02,far_fraction=1.,previous_nonparticipant=0.,
                previous_withheld=0.,median_x=0.,median_y=-29.)


class RetrospectiveTests(unittest.TestCase):
    def test_distance_alone_and_short_restart_are_insufficient(self):
        s=stationary_profile();self.assertEqual(evidence_reason(s),'persistent_static_technical_area')
        self.assertIsNone(evidence_reason(dict(s,far_fraction=0.)))
        self.assertIsNone(evidence_reason(dict(s,duration=1.2)))
        self.assertIsNone(evidence_reason(dict(s,motion_samples=0)))
        self.assertIsNone(evidence_reason(s,has_play=True))

    def test_known_participation_protects_entry_and_exit(self):
        rows=[row(i,(0,-20) if 45<=i<=55 else (0,-38)) for i in range(100)]
        play=reliable_play(rows,11.16)
        self.assertTrue(play)
        parts=list(episodes(rows,play,11.16))
        self.assertTrue(all(abs(p['i']-j)>33 for part in parts for p in part for j in play))
        self.assertTrue(parts)

    def test_confident_role_history_protection(self):
        rows=[row(i,role='referee',team='unknown') for i in range(8)]
        for p in rows:p.update(yellow=True,membership='official')
        self.assertTrue(corroborated_special_history(rows))
        self.assertTrue(protected_role(row(0,role='goalkeeper',team='team_1')))
        self.assertFalse(protected_role(row(0,role='goalkeeper',team='unknown')))

    def test_fragment_continuation_is_only_a_veto(self):
        p=row(10);q=row(9,track='b')
        self.assertTrue(continuation_veto([p],{}, {9:[q]},11.16))
        q['lab']=np.array([90.,90.,90.])
        self.assertFalse(continuation_veto([p],{}, {9:[q]},11.16))

    def test_reversible_membership_decision(self):
        p=row(1);q=apply([p],{p['key']:'persistent_static_technical_area'})[0]
        self.assertEqual(q['prior_membership'],'active')
        self.assertEqual(q['membership'],'nonparticipant')
        self.assertEqual(q['team'],p['team'])
        self.assertIsNone(q['display']);self.assertFalse(q['analytics_eligible'])
        self.assertEqual(p['membership'],'active')


if __name__=='__main__':unittest.main()
