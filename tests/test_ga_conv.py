import unittest

import torch
from torch import nn

from models import DGPLCorrected, GAConv


class GAConvTests(unittest.TestCase):
    def test_dgpl_forward(self):
        dgpl = DGPLCorrected(8, latent_dim=4).eval()
        alpha, mu, logvar = dgpl(torch.randn(2, 8, 16, 16))
        self.assertEqual(alpha.shape, (2, 1, 1, 1))
        self.assertEqual(mu.shape, (2, 4))
        self.assertEqual(logvar.shape, (2, 4))
        self.assertTrue(torch.all((alpha >= 0) & (alpha <= 1)))

    def test_ga_conv_and_scff_forward(self):
        for batch in (1, 3):
            model = GAConv(8, 12, k=(3, 5)).eval()
            attention = []
            hook = model.softmax.register_forward_hook(lambda _, __, out: attention.append(out))
            with torch.no_grad():
                output, kl = model(torch.randn(batch, 8, 16, 16), return_kl=True)
            hook.remove()
            self.assertEqual(output.shape, (batch, 12, 16, 16))
            self.assertEqual(kl.shape, ())
            self.assertEqual(attention[0].shape, (batch, 2, 12, 1, 1))
            self.assertTrue(torch.allclose(attention[0].sum(dim=1), torch.ones_like(attention[0][:, 0])))
            self.assertEqual(len(model.last_weighted_kernels), 2)
            self.assertEqual(model.last_weighted_kernels[0].shape[0], batch)

    def test_kl_changes_dgpl_gradient(self):
        model = GAConv(8, 8).train()
        output, kl = model(torch.randn(2, 8, 12, 12), return_kl=True)
        parameter = model.dgpl.fc_mu[0].weight
        task = output.square().mean()
        task_grad = torch.autograd.grad(task, parameter, retain_graph=True)[0]
        total_grad = torch.autograd.grad(task + 0.01 * kl, parameter)[0]
        self.assertGreater((total_grad - task_grad).abs().max().item(), 0)

    def test_minimal_model_forward(self):
        model = nn.Sequential(GAConv(3, 8), GAConv(8, 8), nn.Conv2d(8, 1, 1)).eval()
        with torch.no_grad():
            output = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(output.shape, (2, 1, 32, 32))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_forward(self):
        model = GAConv(8, 8, k=(3, 5)).cuda().eval()
        with torch.no_grad():
            output = model(torch.randn(2, 8, 16, 16, device="cuda"))
        self.assertEqual(output.shape, (2, 8, 16, 16))


if __name__ == "__main__":
    unittest.main()
