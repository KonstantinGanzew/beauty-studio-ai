"""Full-frame neural facial-skin segmentation; body skin remains a separate model output."""
import cv2
import numpy as np

from .face_parser import FaceParser


class FaceSkinEngine:
    def __init__(self, parser: FaceParser, body_skin):
        self.parser, self.body_skin = parser, body_skin

    def predict(self, source, region='both', checkpoint=lambda: None):
        if region not in ('face', 'both'):
            raise ValueError('Detailed facial skin supports face or both; body-only uses the standard model.')
        checkpoint()
        probability = self.parser.probabilities(source)[..., 1]
        checkpoint()
        probability = cv2.resize(probability, source.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        if region == 'both':
            body = self.body_skin.predict(source, 'body')
            checkpoint()
            probability = np.maximum(probability, body)
        return probability, {
            'enabled': True, 'region': region, 'context': 'full_frame', 'facial_class': 1,
            'providers': self.parser.session.get_providers(), 'fallback': self.parser.fallback,
            'model_sha256': self.parser.card['sha256'], 'body_provider': 'MediaPipe CPU' if region == 'both' else None,
            'body_combination': 'maximum probability before threshold/protection' if region == 'both' else None,
        }
