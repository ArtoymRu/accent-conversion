import unittest
import numpy as np
import torch
from src.conditional_evaluate import regional_quality
from src.conditional_train import Direct


class ConditionalControls(unittest.TestCase):
    def test_restore_refuses_unverified_snapshot_without_writing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from restore_conditional import main
        with TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'restored'
            with self.assertRaises(SystemExit):main(root/'missing.txt',output)
            self.assertFalse(output.exists())

    def test_boundary_velocity_excludes_removed_interval(self):
        x=np.zeros((32,4));x[21:]=1
        q=regional_quality(x,x,'boundary')
        self.assertEqual(q['nmse'],0)
        self.assertEqual(q['velocity'],0)
        self.assertAlmostEqual(q['center_cosine'],1)

    def test_direct_head_cannot_read_masked_latent_slots(self):
        torch.manual_seed(17);head=Direct()
        torch.nn.init.normal_(head.out.weight,std=.2)
        B=torch.randn(2,32,768);base=torch.randn(2,56,768)
        visible=torch.ones(2,56,dtype=torch.bool);visible[:,11:45]=False
        changed=base.clone();changed[~visible]=1000
        with torch.no_grad():
            a=head(B,base,visible);b=head(B,changed,visible)
        torch.testing.assert_close(a,b,atol=0,rtol=0)


if __name__=='__main__':unittest.main()
