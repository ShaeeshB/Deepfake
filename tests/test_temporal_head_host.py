import numpy as np, pytest, torch
from deepfake.tools import temporal_head
from deepfake.tools.system2 import disk_tensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_host_ram_training_matches_gpu():
    # training rows in pinned host RAM must give the same model as rows on the GPU
    g = torch.Generator().manual_seed(0)
    X = torch.randn(300, 16, 32, generator=g).half(); y = (torch.rand(300, generator=g) > 0.5).long()
    torch.backends.cudnn.deterministic = True
    m_gpu = temporal_head.train(X.cuda(), y.cuda(), seed=1, epochs=2)
    m_cpu = temporal_head.train(X.pin_memory(), y.cuda(), seed=1, epochs=2)
    np.testing.assert_allclose(temporal_head.predict(m_gpu, X), temporal_head.predict(m_cpu, X), atol=1e-5)
    Xd = disk_tensor(tuple(X.shape)); Xd[:] = X                       # file-backed rows (what Fitted uses) give the same model too
    m_disk = temporal_head.train(Xd, y.cuda(), seed=1, epochs=2)
    np.testing.assert_allclose(temporal_head.predict(m_gpu, X), temporal_head.predict(m_disk, X), atol=1e-5)
