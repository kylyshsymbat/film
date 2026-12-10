import unittest
from kino_dna import profile,features,recommend,explain
from train_kino_dna import training_examples

class ConstantModel:
    def predict(self,rows):return [4.2 for _ in rows]

class KinoDnaTests(unittest.TestCase):
    def test_profile_and_cold_start(self):
        self.assertEqual(profile([],{} )['mean'],3.0)
        self.assertEqual(recommend([],{},model=ConstantModel())['safe'],[])
        p=profile([('a',5),('b',1)],{'a':['Drama'],'b':['Comedy']})
        self.assertEqual(p['genre_means']['Drama'],5)
        self.assertEqual(p['genre_counts']['Comedy'],1)

    def test_target_not_in_own_features(self):
        splits={'u':([{'movieId':'a','rating':'5','timestamp':'1'},
                       {'movieId':'b','rating':'1','timestamp':'2'}],[])}
        x,y,_=training_examples(splits,{'a':['Drama'],'b':['Comedy']})
        self.assertEqual(x[0][-6],3.0)
        self.assertEqual(x[1][-6],5.0)
        self.assertEqual(list(y),[5,1])

    def test_surprise_requires_novelty_and_link(self):
        movies=[{'t':'liked','g':['Drama'],'d':'family and friendship','r':9},
                {'t':'novel','g':['Drama','Sci-Fi'],'d':'family and friendship','r':8},
                {'t':'unrelated','g':['Horror'],'d':'blood and monsters','r':8}]
        result=recommend(movies,{'liked':5},model=ConstantModel())
        self.assertEqual([m['t'] for m in result['surprise']],['novel'])
        self.assertIn('liked',result['surprise'][0]['explanation'])
        self.assertEqual(explain({},None,None),'Пока мало оценок для надёжного объяснения связи.')

if __name__=='__main__':unittest.main()
