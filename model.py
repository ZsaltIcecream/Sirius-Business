import torch
import torch.nn as nn

class LightCurveNN(nn.Module):
    def __init__ (self, number_of_classes=3, in_channels=3):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=16, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
                        
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )    
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32, number_of_classes)
        )

    def forward(self, feats):
        feats = self.features(feats)
        feats = feats.view(feats.size(0), -1)
        feats = self.classifier(feats)
        return feats
    
def load_model(weights_path, device="cpu"):
    model = LightCurveNN(3, in_channels=3)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()