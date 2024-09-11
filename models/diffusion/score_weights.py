import torch
import torch.nn as nn


class ScoreWeights(nn.Module):
    """Model for the score weights"""

    def __init__(self, num_score_policies):
        super(ScoreWeights, self).__init__()
        self.score_weights = nn.Parameter(
            torch.FloatTensor(
                [1 / num_score_policies for _ in range(num_score_policies)]
            ),
            requires_grad=True,
        )

    def forward(self, x):
        """x: num_score_policies x batch x action_dim x horizon"""

        wscore = torch.sum(x * self.score_weights[:, None, None, None], dim=0)
        return wscore

    def normalize_weights(self):
        """Keep the sum 1"""
        self.score_weights.div_(torch.sum(self.score_weights, dim=0))
