
import torch
from Residual_Unet import ResUnet_TimeEmbedding
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import tqdm

# Custom Dataset pour CelebA
class CelebADataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.images = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image

BATCH = 32
EPOCHS = 100

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # RGB normalization
])

train_dataset = CelebADataset('./data/celeba/img_align_celeba', transform=transform)

train_dataset = Subset(train_dataset, range(5000))

print(len(train_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

class DiffusionModel():
    def __init__(self, T = 1000, beta1 = 0.0001, betaT = 0.02, device = "cpu"):
        self.device = device
        self.T = T
        self.beta = torch.linspace(beta1, betaT, self.T).to(self.device)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
        self.sigma2 = (1-torch.cat((torch.tensor([1]).to(self.device), self.alpha_bar[:-1])))/(1-self.alpha_bar)*self.beta

        self.unet = ResUnet_TimeEmbedding(3, 3, 512).to(self.device)  
        self.train_loader = None

    def setup_train_loader(self, train_loader):
        self.train_loader = train_loader
    
    def load_model(self, pth: str):
        self.unet.load_state_dict(torch.load(pth, map_location=self.device))

    def save_model(self, pth: str):
        torch.save(self.unet.state_dict(), pth)


    def train(self, train_loader, epochs = 1000, lr = 0.0002):
        self.unet.train()
        self.setup_train_loader(train_loader)

        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(params=self.unet.parameters(), lr = lr)

        for epoch in range(epochs):
            loss_epoch = 0
            for i, x0 in enumerate(self.train_loader):
                if i%100 == 0:
                    print(f" batch : {i}/{len(self.train_loader)}")
                batch = x0.shape[0]
                t = torch.randint(0, self.T, size=(batch, 1)).to(self.device)  # shape [batch, 1]
                noise = torch.randn_like(x0).to(self.device)
                x0 = x0.to(self.device)

                alpha_bar_t = self.alpha_bar[t.squeeze()].view(batch, 1, 1, 1)
                xt = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise

                noise_pred = self.unet(xt, t)

                optimizer.zero_grad()
                loss = criterion(noise_pred, noise)
                loss.backward()
                optimizer.step()
                loss_epoch += loss.item()

            print(f" epoch : {epoch} - {epoch/EPOCHS*100} % | Loss {loss_epoch/len(self.train_loader)}")
            if epoch % 10 == 0:
                self.save_model( f'checkpoint_epoch_{epoch}.pth')

        self.save_model( f'checkpoint_final.pth')

    def sample(self, size):
        self.unet.eval()
        with torch.no_grad():
            xt = torch.randn(size).to(self.device)
            xt_save = [xt.detach().cpu().clone()]
            for t in tqdm.tqdm(reversed(range(self.T))):
                t_tensor = torch.full((size[0], 1), t, dtype=torch.long).to(self.device)
                noise_pred = self.unet(xt, t_tensor)
                alpha_t = self.alpha[t]
                alpha_bar_t = self.alpha_bar[t]
                sigma2_t = self.sigma2[t]

                if t > 0:
                    z = torch.randn_like(xt).to(self.device)
                else:
                    z = torch.zeros_like(xt).to(self.device)

                xt = (1 / torch.sqrt(alpha_t)) * (xt - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * noise_pred) + torch.sqrt(sigma2_t) * z
                if t%300 == 0:
                    xt_save.append(xt.detach().cpu().clone())
        
        return xt, torch.stack(xt_save)
    
    def denormalize(self, x):
        # Inverse de la normalisation (0.5, 0.5)
        x = x * 0.5 + 0.5
        x = torch.clamp(x, 0, 1)
        return x
    
    def visualize(self, x0):
        x0 = self.denormalize(x0)
        T, B,C,H,W = x0.shape
        x0 = x0.permute(0, 3 , 1 ,4, 2)
        x0 = x0.reshape(T, H, W*B, C)
        x0 = x0.detach().cpu().numpy()
        plt.figure(figsize=(10,10))
        for xts in x0:
          xts_upscaled = cv2.resize(xts, dsize= None, fx=10, fy=10)
          plt.subplot(2,2)
          plt.imshow(xts)
          plt.axis("off")
          plt.show()

    def visualize(self, x0):
      x0 = self.denormalize(x0)

      T, B, C, H, W = x0.shape

      x0 = x0.detach().cpu()

      fig, axes = plt.subplots(
          B, T,
          figsize=(T * 2, B * 2)
      )

      if B == 1:
          axes = axes[None, :]
      if T == 1:
          axes = axes[:, None]

      for b in range(B):
          for t in range(T):

              img = x0[t, b]

              # (C,H,W) -> (H,W,C)
              img = img.permute(1, 2, 0).numpy()

              axes[b, t].imshow(img)
              axes[b, t].axis("off")

              if b == 0:
                  axes[b, t].set_title(f"t={t}")

      plt.tight_layout()
      plt.show()


if __name__ == '__main__':
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    DM = DiffusionModel(device=device)

    #DM.train(train_loader, EPOCHS)
    DM.load_model("checkpoint_final.pth")
    x0, xts = DM.sample(size= (6, 3, 64, 64))
    print(x0.shape)
    print(xts.shape)
    DM.visualize(xts)

    
    

    



    