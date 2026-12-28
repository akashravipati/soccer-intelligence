"""Conservative assistant constraint checks without video/model inference."""
import unittest
from unittest.mock import patch
import numpy as np

from final_review import assistant_evidence, y_adjust, soft_error, proposals, continuity_filter


def official(i, y=-30., status='provisional', subtype='assistant_candidate'):
    return dict(i=i, track='one', key=str(i), role='referee', membership='official',
                xy=np.array([i*.2,y]), feet=np.array([i*.2,y]), yellow=True,
                official_subtype=subtype, status=status, raw={'class':'referee'})


class AssistantCalibrationTests(unittest.TestCase):
    def test_moving_far_official_only(self):
        self.assertTrue(assistant_evidence([official(i) for i in range(20)],11.16))
        self.assertFalse(assistant_evidence([official(i,y=0) for i in range(20)],11.16))
        self.assertFalse(assistant_evidence([official(i,status='accepted') for i in range(20)],11.16))
        rows=[official(i) for i in range(20)]
        for r in rows:r['xy'][0]=0
        self.assertFalse(assistant_evidence(rows,11.16))

    def test_soft_constraint_anchors_near_touchline(self):
        h=y_adjust(np.eye(3),1.5)
        np.testing.assert_allclose(h@np.array([10,34,1]),[10,34,1])
        self.assertLess(soft_error([dict(feet=[0,-30])],h),soft_error([dict(feet=[0,-30])],np.eye(3)))
        self.assertEqual(soft_error([dict(feet=[0,-35])],np.eye(3)),0)

    def test_paint_veto(self):
        h=np.eye(3); paint=dict(paint_within_10px=.8,paint_median_px=2)
        far=dict(n=100,median=3,support=.8)
        with patch('final_review.alignment',return_value=paint),patch('final_review.valid',return_value=True),\
             patch('final_review.delta',return_value=1),patch('final_review.far_compare',return_value=(far,far)):
            result=proposals(1,h,[dict(feet=[0,-30],key='a')],None,[])
        self.assertIsNone(result['selected'])
        self.assertTrue(all(p['reason']=='far_paint_no_improvement' for p in result['attempts']))

    def test_continuity_rejects_isolated_or_disagreeing_corrections(self):
        h=np.eye(3);base={i:h for i in range(6)}
        motion={i:dict(accepted=True,transform=h) for i in range(1,6)}
        isolated={2:dict(selected={'h':h})}
        self.assertEqual(continuity_filter(base,isolated,motion),{})
        sustained={i:dict(selected={'h':h}) for i in (1,2,3)}
        with patch('final_review.delta',return_value=3):
            self.assertEqual(continuity_filter(base,sustained,motion),{})


if __name__=='__main__':unittest.main()
