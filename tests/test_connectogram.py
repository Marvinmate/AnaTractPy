"""Independent fixture for the isolated MNE renderer image."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("mne_connectivity"), "requires the MNE environment")
class Connectogram(unittest.TestCase):
    def test_edges_and_rendering(self):
        import pandas as pd
        from anatractpy.visualization import connectogram_graph, make_connectogram

        matrix = pd.DataFrame([[2.,1.,0.],[0.,1.,3.]],index=["Left-A","Left-B"],
                              columns=["1:PrG-target","2:STG-target","3:LOcC-target"])
        graph = connectogram_graph(matrix, "left", 1)
        self.assertEqual(set(graph["items"]), set(matrix.index) | set(matrix.columns))
        self.assertEqual(graph["edges"], [("Left-A","1:PrG-target",2.),("Left-B","3:LOcC-target",3.)])
        with tempfile.TemporaryDirectory() as directory:
            png,svg=Path(directory)/"plot.png",Path(directory)/"plot.svg"
            plot=make_connectogram(matrix,"left",png,svg,"Fixture",1)
            self.assertEqual(plot["edges"],graph["edges"])
            self.assertGreater(png.stat().st_size,1000)
            for color in ("#1f77b4","#ff7f0e"):
                self.assertIn("stroke: "+color,svg.read_text())

if __name__ == "__main__":
    unittest.main()
