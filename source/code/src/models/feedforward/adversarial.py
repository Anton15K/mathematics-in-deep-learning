import torch


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, strength):
        ctx.strength = strength
        return signal.view_as(signal)

    @staticmethod
    def backward(ctx, grad_output):
        ### YOUR CODE HERE
        return -ctx.strength * grad_output, None


class GradientReversalLayer(torch.nn.Module):
    def __init__(self, strength=1.0):
        super().__init__()
        self.strength = float(strength)

    def forward(self, signal):
        return GradientReversalFunction.apply(signal, self.strength)


class GAN(torch.nn.Module):
    def __init__(
            self,
            channels,
            gradient_reversal_strength=1.0,
            activation=lambda: torch.nn.LeakyReLU(negative_slope=0.5)
        ):
        ## YOUR CODE HERE
        super().__init__()
        self.generator_discriminator_bridge = GradientReversalLayer(gradient_reversal_strength)
        self.gradient_reversal = self.generator_discriminator_bridge

        def build_layers(widths):
            layers = []
            for index, (in_features, out_features) in enumerate(zip(widths, widths[1:])):
                layers.append(torch.nn.Linear(in_features, out_features))
                if index < len(widths) - 2:
                    layers.append(activation())
            return layers

        self.generator = torch.nn.Sequential(*build_layers(channels), torch.nn.Tanh())
        self.discriminator = torch.nn.Sequential(*build_layers(channels[::-1]))
        self.classifier = torch.nn.Linear(channels[0], 1)
            # Fallback code for Task 2: keep the GAN runnable before the student solution is written.

    def discriminate(self, signal):
        signal = signal.reshape(signal.shape[0], -1)
        features = self.discriminator(signal)
        return self.classifier(features).flatten()

    def forward(self, batch):
        ## YOUR CODE HERE
            # Fallback code for Task 2: keep forward runnable before the student solution is written.
        noise = batch['data']['noise']
        generated = self.generator(noise)
        reversed_generated = self.generator_discriminator_bridge(generated)
        discriminator_input = reversed_generated

        real = batch['data'].get('real', batch['data'].get('image'))
        if real is not None:
            real = real.reshape(real.shape[0], -1)
            discriminator_input = torch.cat(
                [
                    reversed_generated.reshape(reversed_generated.shape[0], -1),
                    real,
                ],
                dim=0,
            )

        discriminator_scores = self.discriminate(discriminator_input)
        fake_scores = discriminator_scores[:generated.shape[0]]
        batch['signals'] = {
            'generated': generated,
            'discriminator_scores': discriminator_scores,
            'fake_scores': fake_scores,
            'discriminator_logits': discriminator_scores,
            'fake_logits': fake_scores,
        }

        if real is not None:
            real_scores = discriminator_scores[generated.shape[0]:]
            batch['signals']['real_scores'] = real_scores
            batch['signals']['real_logits'] = real_scores

        batch['postprocessed'] = {
            'discriminator_score': discriminator_scores,
            'fake_score': fake_scores,
            'discriminator_probability': torch.sigmoid(discriminator_scores),
            'fake_probability': torch.sigmoid(fake_scores),
        }
        if real is not None:
            batch['postprocessed']['real_score'] = batch['signals']['real_scores']
            batch['postprocessed']['real_probability'] = torch.sigmoid(batch['signals']['real_scores'])
        return batch
