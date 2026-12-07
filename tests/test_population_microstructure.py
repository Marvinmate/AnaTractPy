"""Independent numerical and serialization checks on synthetic tensor maps."""
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
from anatractpy.population.products import fa_class, sample_metric, write_scalars


class MatchedMicrostructure(unittest.TestCase):
    def test_missing_fa_titles_require_all_streamlines_at_each_threshold(self):
        from unittest.mock import patch
        from anatractpy.population import figures

        method = 'Population_Mean_FA'
        white = (Path('white.tck'), figures.COLORS['white'])
        blue = (Path('blue.tck'), figures.COLORS['blue'])
        with patch.object(figures, 'raw_tck', return_value=(None, [0, 1])):
            for level in figures.LEVELS:
                title = f'{method}   {level}%'
                self.assertEqual(figures.panel_title(method, level, [white], 2), title + '   FA data missing')
                self.assertEqual(figures.panel_title(method, level, [white, blue], 3), title)
                self.assertEqual(figures.panel_title(method, level, [], 0), title)
                self.assertEqual(figures.panel_title(method, level, [white], 3), title)
                self.assertEqual(figures.panel_title('Consensus_Centroid', level, [white], 2), f'Consensus_Centroid   {level}%')

    def test_boundaries(self):
        self.assertEqual(fa_class(np.nan),'white')
        self.assertEqual(fa_class(np.inf),'white')
        self.assertEqual(fa_class(-np.inf),'white')
        self.assertEqual(fa_class(0.),'purple')
        self.assertEqual(fa_class(1.),'yellow')
        for boundary,below,at in ((.375,'purple','blue'),(.400,'blue','teal'),(.425,'teal','green'),(.450,'green','yellow')):
            self.assertEqual(fa_class(np.nextafter(boundary,-np.inf)),below)
            self.assertEqual(fa_class(boundary),at)
            self.assertEqual(fa_class(np.nextafter(boundary,np.inf)),at)

    def test_subject_local_match_indices_and_oblique_grid(self):
        shape = (9,10,11)
        affine = np.array([[0,-2,0,31],[1.5,0,0,-5],[0,0,1.25,3],[0,0,0,1.]])
        data = np.indices(shape)[0].astype(float)/16
        vox = np.zeros((3,24,3))+2
        vox[0,:,0] = np.linspace(1.25,3.75,24)
        vox[1,:,0] = np.linspace(4.5,6,24)
        vox[2,-1,0] = -1  # incomplete physical coverage
        pts = nib.affines.apply_affine(affine,vox)
        class Fixture:
            def points(self,i):
                return pts
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(3):
                image = nib.Nifti1Image(data+i/16,affine)
                file = Path(tmp)/f'participant_{i}.nii.gz'
                nib.save(image,file)
                rows.append({'fa':file} if i<2 else {})
            indices = np.array([[0,1,-1,2],[1,-1,-1,-1],[0,0,0,0]])
            means,sd,n = sample_metric(Fixture(),rows,'fa',image,indices)
            np.testing.assert_array_equal(n,[2,1,0,0])
            subject_means = np.array([2.5,5.25+1])/16
            self.assertAlmostEqual(means[0],subject_means.mean())
            self.assertAlmostEqual(sd[0],subject_means.std(ddof=1))
            self.assertAlmostEqual(means[1],5.25/16)
            self.assertTrue(np.isnan(means[2:]).all() and np.isnan(sd[1:]).all())
            wrong = nib.Nifti1Image(data,np.eye(4))
            with self.assertRaisesRegex(ValueError,'affine'):
                sample_metric(Fixture(),rows,'fa',wrong,indices)

    def test_scalar_values_align_to_variable_vertex_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'tracks.tsf'
            write_scalars(file,[2,7,11],[.125,np.nan,.5])
            data = np.fromfile(file,dtype='<f4',offset=128)
            np.testing.assert_equal(data,[.125,.125,np.nan,-1,-1,-1,-1,np.nan,.5,.5,.5,np.nan,np.inf])


    def test_all_six_class_files_follow_the_tsv_and_reclassify(self):
        import csv
        from unittest.mock import patch
        from anatractpy.population.products import COLORS, LEVELS, microstructure, save_tck, reclassify_fa
        from anatractpy.population import figures, products
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            norm = root/'input'
            source = norm/'stratified'
            source.mkdir(parents=True)
            points = np.empty((6,24,3),np.float32)
            data = np.zeros((13,27,5),np.float64)
            for k,value in enumerate([.25,.3875,.4125,.4375,.5,np.nan]):
                points[k] = np.column_stack([np.full(24,2*k+1),1+np.arange(24),np.full(24,2)])
                data[2*k+1:2*k+3] = value
            image = nib.Nifti1Image(data,np.eye(4))
            path = root/'fa.nii.gz'
            nib.save(image,path)
            np.save(norm/'fit_indices.npy',np.tile(np.arange(6),(2,1)))
            for tag in ['master',*(f'presence-{t/100}' for t in LEVELS)]:
                save_tck(source/(tag+'.tck'),points)
                (source/(tag+'.tsv')).write_text('master_index\tn_present\tfrequency\n'+
                                                 ''.join(f'{i}\t2\t1.0\n' for i in range(6)))
                nib.save(image,source/(tag+'_density.nii.gz'))
            with patch('anatractpy.population.products.Population') as population:
                population.return_value.points.return_value = points
                microstructure([{'fa':path},{}],image,None,norm,root)
            folder = root/'Population_Mean_FA'
            for level in LEVELS:
                stem = f'Population_Mean_FA_{level}'
                with (folder/(stem+'.tsv')).open() as f:
                    rows = list(csv.DictReader(f,delimiter='\t'))
                self.assertEqual([r['fa_class'] for r in rows],list(COLORS))
                self.assertEqual([r['fa_n_valid'] for r in rows],['1','1','1','1','1','0'])
                self.assertEqual(rows[-1]['fa_raw_mean'],'NA')
                self.assertTrue(all(r['md_raw_mean']=='NA' and r['md_n_valid']=='0' for r in rows))
                for i,r in enumerate(rows):
                    group = nib.streamlines.load(folder/'classes'/f"{stem}_{r['fa_class']}.tck").streamlines
                    self.assertEqual(len(group),1)
                    np.testing.assert_array_equal(group[0],points[i])

            self.assertEqual(figures.fa_palette(folder),(COLORS,products.FA_LABELS))

            # Emulate a published v0.6.2 export with its original display classes.
            legacy_root = root/'legacy'
            legacy_root.mkdir()
            def legacy_class(x):
                if not np.isfinite(x):
                    return 'white'
                return ('gray','yellow','green','blue')[np.searchsorted([.30,.35,.40],x,side='right')]
            with patch.object(products,'COLORS',products.LEGACY_COLORS), \
                 patch.object(products,'fa_class',legacy_class), \
                 patch.object(products,'Population') as population:
                population.return_value.points.return_value = points
                microstructure([{'fa':path},{}],image,None,norm,legacy_root)
            legacy = legacy_root/'Population_Mean_FA'
            self.assertEqual(figures.fa_palette(legacy),(products.LEGACY_COLORS,products.LEGACY_FA_LABELS))
            converted = reclassify_fa(legacy,root/'converted')
            self.assertEqual(figures.fa_palette(converted),(COLORS,products.FA_LABELS))
            with self.assertRaises(ValueError):
                reclassify_fa(legacy,converted)
            for t in ('master',*map(str,LEVELS)):
                stem = f'Population_Mean_FA_{t}'
                with (folder/(stem+'.tsv')).open() as expected, (converted/(stem+'.tsv')).open() as actual:
                    self.assertEqual(list(csv.DictReader(expected,delimiter='\t')),
                                     list(csv.DictReader(actual,delimiter='\t')))
                if t == 'master':
                    continue
                for ext in ('.tck','.tsf'):
                    self.assertEqual((legacy/(stem+ext)).read_bytes(),(converted/(stem+ext)).read_bytes())
                for label in COLORS:
                    original = folder/'classes'/f'{stem}_{label}.tck'
                    migrated = converted/'classes'/f'{stem}_{label}.tck'
                    a = nib.streamlines.load(original).streamlines
                    b = nib.streamlines.load(migrated).streamlines
                    self.assertEqual(len(a),len(b))
                    for x,y in zip(a,b):
                        np.testing.assert_array_equal(x,y)
            (converted/'classes'/'Population_Mean_FA_50_gray.tck').touch()
            with self.assertRaisesRegex(ValueError,'mixed'):
                figures.fa_palette(converted)
