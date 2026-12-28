"""Focused checks of full-recording calibration gates and frozen pilot replay."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np

try:
    import scipy
except ImportError:
    scipy=None


@unittest.skipUnless(scipy,"Run in existing outputs/pnl-env environment")
class FullPitchTests(unittest.TestCase):
    def test_flow_components_restart(self):
        from full_pitch import components
        from hybrid_pitch import transfer
        step=np.array([[1,0,5],[0,1,0],[0,0,1.]])
        records={1:dict(accepted=True,transform=step),2:dict(accepted=False,transform=None),
                 3:dict(accepted=True,transform=step)}
        transforms,ids,ranges=components(records,4)
        self.assertEqual(ids,{0:0,1:0,2:2,3:2})
        self.assertEqual(ranges,[range(0,2),range(2,4)])
        transform=transfer(transforms,2,3)
        np.testing.assert_allclose(transform/transform[2,2],step)

    def test_provisional_and_failed_check(self):
        from full_pitch import classify_candidate
        h=np.eye(3);transforms={0:h,1:h,2:h};ids={0:0,1:0,2:0}
        group={"circle":np.array([[0,0],[200,60],[300,80]]),"halfway":np.array([[200,40]])}
        paint={"paint_median_px":4,"paint_within_10px":.7}
        with patch("full_pitch.valid",return_value=True),patch("full_pitch.alignment",return_value=paint):
            p=classify_candidate(1,h,0,{},set(),transforms,ids,None,"view")
            self.assertEqual(p["status"],"provisional")
            with patch("full_pitch.named_errors",return_value={"circle":[3,4,5],"halfway":[5]}):
                a=classify_candidate(1,h,0,{2:group},{2},transforms,ids,None,"view")
                self.assertEqual(a["status"],"accepted")
            with patch("full_pitch.named_errors",return_value={"circle":[21],"halfway":[5]}):
                self.assertIsNone(classify_candidate(1,h,0,{2:group},{2},transforms,ids,None,"view"))
            weak={"halfway":np.array([[200,40],[210,80]])}
            self.assertIsNone(classify_candidate(1,h,0,{2:weak},{2},transforms,ids,None,"view"))
            with patch("full_pitch.alignment",return_value={"paint_median_px":4,"paint_within_10px":.44}):
                self.assertIsNone(classify_candidate(1,h,0,{},set(),transforms,ids,None,"view"))

    def test_continuity_boundary(self):
        from full_pitch import select
        h=np.diag([.05,.05,1.]);h[:2,2]=[-48,-30]
        def option(i):
            return dict(method="provisional_view",h=h,anchor=i,score=[0,0],
                        paint={"paint_median_px":3},nearest=None,status="provisional")
        transforms={0:np.eye(3),1:np.eye(3)}
        motion={1:dict(accepted=False,transform=None)}
        result=select({0:[option(0)],1:[option(1)]},transforms,[range(0,1),range(1,2)],{},motion)
        self.assertEqual(result[0]["status"],"provisional")
        self.assertEqual(result[1]["reason"],"flow_boundary")

    def test_reporting_and_annotation_budget(self):
        from full_pitch import report,suggest
        rows={i:dict(status="rejected" if i<80 else "provisional" if i<120 else "accepted")
              for i in range(150)}
        r=report(rows,10)
        self.assertEqual(r["accepted"],30)
        self.assertEqual(r["longest_rejected"]["frames"],80)
        self.assertEqual(r["longest_without_accepted"]["frames"],120)
        anchors={i:dict(h=np.eye(3),automatic=None) for i in range(0,150,11)}
        suggestions=suggest(rows,anchors,{i:0 for i in rows},{},4)
        self.assertEqual(len(suggestions),4)
        self.assertEqual([s["role"] for s in suggestions],["fit","validation","fit","validation"])


@unittest.skipUnless(scipy and Path("outputs/hybrid-owner-reviewed-25s/homographies.json").is_file(),
                     "Reviewed pilot cache required")
class CachedPilotTests(unittest.TestCase):
    def test_frozen_pilot_no_video_processing(self):
        from full_pitch import pilot_inputs,select
        from hybrid_pitch import flows,read,START,END,MOTION
        pilot,provisional,*_=pilot_inputs()
        options={}
        for i,h in pilot.items():
            status="provisional" if i in provisional else "accepted"
            options[i]=[] if h is None else [dict(method=status+"_frozen_pilot",h=h,anchor=i,
                score=[0,0],paint={"paint_median_px":0},nearest=None,status=status)]
        motion={int(i):v for i,v in read(MOTION)["value"].items()}
        result=select(options,flows(),[range(START,END)],pilot,motion)
        self.assertEqual(sum(r["status"]=="accepted" for r in result.values()),248)
        self.assertEqual(sum(r["status"]=="provisional" for r in result.values()),10)
        self.assertEqual(sum(r["status"]=="rejected" for r in result.values()),21)


if __name__=="__main__":unittest.main()
