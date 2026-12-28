"""Targeted checks for reversible participant decisions."""
import unittest
import numpy as np

from participant_filter import membership, role_decision, yellow_appearance


def row(i, xy, status='provisional', role='player', color='unknown', turf=.1):
    return dict(i=i, xy=None if xy is None else np.array(xy), status=status,
                role=role, baseline_role=role, baseline_team='team_1',
                yellow=False, color_team=color, turf=turf)


class ParticipantTests(unittest.TestCase):
    def test_restart_history(self):
        rows=[row(i,[20,-20] if i<10 else [20,-35]) for i in range(30)]
        self.assertEqual(membership(rows[-1],rows,11)[0],'active')

    def test_sideline_and_provisional_uncertainty(self):
        rows=[row(i,[20,-32]) for i in range(30)]
        self.assertEqual(membership(rows[-1],rows,11)[0],'nonparticipant')
        rows=[row(i,[20+i/2,-39],color='team_1',turf=.9) for i in range(30)]
        self.assertEqual(membership(rows[-1],rows,11)[0],'uncertain')

    def test_assistant_and_rejected(self):
        rows=[row(i,[20,-35],role='referee') for i in range(30)]
        self.assertEqual(membership(rows[-1],rows,11),('official','official_role','assistant_candidate'))
        p=row(30,None,status='rejected')
        self.assertEqual(membership(p,[p],11)[0],'uncertain')

    def test_yellow_history_lapse(self):
        rows=[row(i,[0,0],role='referee' if i%2 else 'player') for i in range(20)]
        for p in rows:p['yellow']=True
        p=rows[0];p['yellow']=False
        self.assertEqual(role_decision(p,rows)[0],'referee')
        p['color_team']='team_1'
        self.assertEqual(role_decision(p,rows)[0],'player')
        p['baseline_role']='goalkeeper'
        self.assertEqual(role_decision(p,rows)[0],'goalkeeper')
        self.assertFalse(yellow_appearance(np.array([19.,34.,23.]),[np.array([30.,-10.,67.])]))


if __name__=='__main__':unittest.main()
