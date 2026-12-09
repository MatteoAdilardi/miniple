import unittest

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def tiny_config(ple_mode):
    return MiniPLEConfig(
        vocab_size=32, max_seq_len=8, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=4,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa",
        loss_backend="chunked", ple_mode=ple_mode,
    )


class PLEModeTests(unittest.TestCase):
    def test_layerwise_matches_packed_outputs_gradients_and_muon_update(self):
        torch.manual_seed(19)
        packed = MiniPLE(tiny_config("packed"))
        layerwise = MiniPLE(tiny_config("layerwise"))
        layerwise.load_state_dict(packed.state_dict())
        self.assertEqual(packed.num_parameters(), layerwise.num_parameters())
        ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])

        packed_output = packed._decoder(ids)
        layerwise_output = layerwise._decoder(ids)
        torch.testing.assert_close(layerwise_output, packed_output, rtol=0, atol=1e-6)
        packed_output.square().mean().backward()
        layerwise_output.square().mean().backward()
        for (packed_name, packed_param), (layer_name, layer_param) in zip(
            packed.named_parameters(), layerwise.named_parameters()
        ):
            self.assertEqual(packed_name, layer_name)
            self.assertEqual(packed_param.grad is None, layer_param.grad is None, packed_name)
            if packed_param.grad is not None:
                torch.testing.assert_close(
                    layer_param.grad, packed_param.grad, rtol=1e-5, atol=1e-6,
                    msg=lambda message: f"{packed_name}: {message}",
                )

        optimizers = [
            MuonAdamW(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.0,
                      betas=(0.9, 0.95), ns_steps=2)
            for model in (packed, layerwise)
        ]
        for optimizer in optimizers:
            optimizer.step()
        for packed_param, layer_param in zip(packed.parameters(), layerwise.parameters()):
            torch.testing.assert_close(layer_param, packed_param, rtol=1e-5, atol=1e-6)

    def test_layerwise_matches_packed_under_cpu_bfloat16_autocast(self):
        torch.manual_seed(23)
        packed = MiniPLE(tiny_config("packed"))
        layerwise = MiniPLE(tiny_config("layerwise"))
        layerwise.load_state_dict(packed.state_dict())
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            packed_output = packed._decoder(ids)
            layerwise_output = layerwise._decoder(ids)
        torch.testing.assert_close(layerwise_output, packed_output, rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA validation requires a GPU")
    def test_layerwise_cuda_forward_and_backward(self):
        torch.manual_seed(29)
        packed = MiniPLE(tiny_config("packed")).cuda()
        layerwise = MiniPLE(tiny_config("layerwise")).cuda()
        layerwise.load_state_dict(packed.state_dict())
        ids = torch.tensor([[1, 2, 3, 4]], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            packed_output = packed._decoder(ids)
            layerwise_output = layerwise._decoder(ids)
        torch.testing.assert_close(layerwise_output, packed_output, rtol=2e-2, atol=2e-2)
        packed_output.float().square().mean().backward()
        layerwise_output.float().square().mean().backward()
        torch.testing.assert_close(
            layerwise.ple_embedding.weight.grad,
            packed.ple_embedding.weight.grad,
            rtol=2e-2,
            atol=2e-2,
        )


if __name__ == "__main__":
    unittest.main()
