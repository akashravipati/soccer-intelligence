"""Tests of bounded offline team assignment, independent of identity tracking."""
import unittest

from temporal_teams import estimates, directional, combine

A, B, U = 'team_1', 'team_2', 'unknown'


def row(i, raw=U, track='1', role='player', possible='', baseline=U):
    return dict(output_frame=str(i), track_id=track, detection_row=f'{track}-{i}',
                final_role=role, final_team=baseline, raw_team=raw,
                raw_status='accepted' if raw != U else 'insufficient_clean_pixels',
                possible_role=possible, role_overlap='False', keeper_confidence='moderate')


class TemporalTeamsTests(unittest.TestCase):
    def test_bidirectional_bridge_and_edges(self):
        rows=[row(i, A if i in (2,3,7,8) else U) for i in range(11)]
        result=estimates(rows,11.16)
        self.assertTrue(all(result[r['detection_row']]['team']==A for r in rows))
        self.assertEqual(result['1-5']['team_reason'],'bidirectional_support')

    def test_single_contradiction_does_not_switch(self):
        rows=[row(i,B if i==5 else A) for i in range(11)]
        result=estimates(rows,11.16)
        self.assertEqual(result['1-5']['team'],A)
        self.assertEqual(result['1-5']['team_reason'],'isolated_contradictory_jersey')

    def test_sustained_switch(self):
        rows=[row(i,A if i<5 else B) for i in range(15)]
        result=directional(rows,11.16)
        self.assertEqual(result['1-8'][0],A)
        self.assertEqual(result['1-9'][0],B)
        self.assertEqual(combine(rows[5],(A,1),(B,0))[0],U)

    def test_abstain_after_gap_or_track_reset(self):
        rows=[row(0,A),row(1,A),row(20,U),row(21,U),row(2,U,track='2')]
        result=estimates(rows,11.16)
        self.assertEqual(result['1-20']['team'],U)
        self.assertEqual(result['2-2']['team'],U)
        rows=[row(i,A if i<2 else U) for i in range(24)]
        self.assertEqual(estimates(rows,11.16)['1-23']['team'],U)
        rows[-1]=row(23,A)
        self.assertEqual(directional(rows,11.16)['1-23'][0],U)

    def test_roles_and_ambiguous_role_evidence(self):
        rows=[row(i,A) for i in range(7)]
        rows[3]=row(3,A,possible='referee')
        rows.append(row(7,B,role='goalkeeper',baseline=B))
        rows.append(row(8,A,role='referee'))
        result=estimates(rows,11.16)
        self.assertEqual(result['1-3']['team'],U)
        self.assertEqual(result['1-7']['team'],B)
        self.assertEqual(result['1-8']['team'],U)


if __name__ == '__main__':
    unittest.main()
