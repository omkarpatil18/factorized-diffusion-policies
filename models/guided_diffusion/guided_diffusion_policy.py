"""Implements guided diffusion policy"""

from models.diffusion.diffusion_policy import DiffusionPolicy


class GuidedDiffusionPolicy(DiffusionPolicy):
    """Internal composition of motion and guidance models"""

    def __init__(self, model, m_model, **kwargs):
        """
        model: DiT- guidance model
        m_model: DiT- motion model
        """
        kwargs["model"] = model
        super().__init__(**kwargs)

        self.g_model = self.model
        self.m_model = m_model
        for param in self.m_model.parameters():
            param.requires_grad = False

    def get_model_pred(self, trajectory, t, g_cond, mm_cond=None):
        """Return model's prediction"""

        guidance = self.g_model(trajectory, t, cond=g_cond)
        # guidance, final_layer_out = self.g_model(trajectory, t, cond=g_cond)
        return self.m_model(
            trajectory,
            t,
            cond=mm_cond,
            guidance=guidance,
            # final_layer_out=final_layer_out,
        )

    def compute_cond_loss(self, batch, mm_policy):
        self.compute_loss(batch)
