import unittest
from evaluate_person_annotations import evaluate, match_boxes, validate_reference
from person_annotations import digest

class PersonAnnotationTests(unittest.TestCase):
    def test_one_to_one_and_unknown_ignore_policy(self):
        prediction=lambda i,box,role='player',team='team_1':dict(detection_row=i,box=box,role=role,raw_team=team,aggregated_team=team)
        annotation=lambda i,box,category:dict(id=str(i),box=box,category=category,source_detection_row=None)
        original={'output_frame':1,'predictions':[prediction(1,[0,0,10,10]),prediction(2,[0,0,10,10]),prediction(3,[20,0,30,10],team=None),prediction(4,[40,0,50,10]),prediction(5,[60,0,70,10],role='referee',team='unknown')]}
        ref={'annotations':[annotation(1,[0,0,10,10],'team_1_player'),annotation(2,[20,0,30,10],'unknown'),annotation(3,[40,0,50,10],'ignore'),annotation(4,[60,0,70,10],'team_2_player'),annotation(5,[80,0,90,10],'referee')]}
        r=evaluate([(original,ref)])
        self.assertEqual((r['detection']['tp'],r['detection']['fp'],r['detection']['fn'],r['detection']['ignored_predictions']),(3,1,1,1))
        self.assertEqual(r['role']['matched_known_role_reference'],2)
        self.assertEqual(r['role']['accuracy'],.5)
        self.assertEqual(r['team']['raw_team']['assigned'],1)
        self.assertEqual(r['team']['raw_team']['abstained'],1)
        self.assertEqual(r['team']['raw_team']['correct_fraction_when_available'],.5)

    def test_reference_incomplete_and_tampered_rejected(self):
        f={'output_frame':1,'predictions':[]}; f['frame_key']=digest(f)
        package={'schema_version':1,'provenance':{'output_size':[100,100]},'team_provenance':{},'frames':[f]}; package['package_id']=digest(package)
        ref={'schema_version':1,'provenance':package['provenance'],'team_provenance':{},'frames':[{'output_frame':1,'frame_key':f['frame_key'],'complete':False,'annotations':[]}]}
        with self.assertRaises(ValueError): validate_reference(package,ref)
        ref['frames'][0]['complete']=True
        self.assertEqual(len(validate_reference(package,ref)),1)
        ref['frames'][0]['frame_key']='wrong'
        with self.assertRaises(ValueError): validate_reference(package,ref)

    def test_cardinality_precedes_iou(self):
        # A can match either detection; B can only match the first.
        g=[{'box':[0,0,10,10]},{'box':[3,0,13,10]}]
        p=[{'box':[0,0,10,10]},{'box':[-3,0,7,10]}]
        matches=match_boxes(g,p,.5)
        self.assertEqual({(i,j) for i,j,s in matches},{(0,1),(1,0)})

if __name__=='__main__': unittest.main()
