# DenseNet：在一个块内，每一层都接收前面所有层的输出作为输入
# 每层内部结构：BN → ReLU → 1×1 卷积 → BN → ReLU → 3×3 卷积
# 先用batch normalization批归一化，对每个通道进行归一化，保证它们在在统一尺度参与运算。
import torch
import torch.nn as nn

# DenseLayer，最小单元
class DenseLayer(nn.Module):
    def __init__(self, in_ch, k):   #k是增长率growth rate，每个DenseLayer会新产出几个通道
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.relu1 = nn.ReLU(inplace=True)
        # nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)
        self.conv1 = nn.Conv2d(in_ch, 4 * k, kernel_size=1, bias = False)   #先降维，减少计算量
        self.bn2 = nn.BatchNorm2d(4 * k)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(4 * k, k, kernel_size=3, padding=1, bias = False)  #产出k个新通道

    def forward(self, x):
        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        return torch.cat([x, out], dim = 1)   #新特征+旧特征

#DenseBlock，堆叠n个DenseLayer
class DenseBlock(nn.Sequential):
    def __init__(self, in_ch, k, n):    #in_ch是输入通道数，k是增长率，n是DenseLayer的个数，第i层的输入通道数是in_ch + i*k
        super().__init__(*[DenseLayer(in_ch + i * k, k) for i in range(n)])

#TransitionLayer，过渡层，放在DenseBlock之间，作用是压缩
class TransitionLayer(nn.Sequential):
    def __init__(self, in_ch, out_ch):   #in_ch是输入通道数，out_ch是输出通道数
        super().__init__(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),  #降维
            nn.AvgPool2d(2)   #下采样，减半
        )

#DenseNet，整体网络结构
class DenseNet(nn.Module):
    def __init__(self, in_ch=1, k=12,layers=(4,4,4), num_classes=10):   #in_ch是输入通道数，k是增长率，layers是每个DenseBlock的DenseLayer个数，num_classes是分类类别数
        super().__init__()
        ch = 2 * k   #初始通道数是2*k
        mods = [nn.Conv2d(in_ch, ch, kernel_size=3, padding=1, bias=False)]
        for i, n in enumerate(layers):
            mods.append(DenseBlock(ch, k, n))
            ch += n * k   #每个块增加n*k个通道
            if i < len(layers) - 1:   # 最后一个块后不需要过渡层
                mods.append(TransitionLayer(ch, ch // 2))   
                ch = ch // 2
        mods += [
            nn.BatchNorm2d(ch),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),   #自适应池化，输出大小为1x1
            nn.Flatten(),   #展平为一维向量
        ]
        self.features = nn.Sequential(*mods)
        self.fc = nn.Linear(ch, num_classes)   #全连接层，输出类别数

    def forward(self, x):
        x = self.features(x)
        x = self.fc(x)
        return x


from torchvision import transforms  #针对图像数据的预处理
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim     #优化器

#Prepare dataset
batch_size = 64
transform = transforms.Compose([
    transforms.ToTensor(),    #将PIL图像数据转为tensor，并归一化到[0,1]
    transforms.Normalize((0.1307,), (0.3081,))    #标准化，均值0.1307和标准差0.3081是通过整体MNIST训练集计算出来的
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

#Design model using Class
model = DenseNet()
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

#Construct loss and optimizer
criterion = torch.nn.CrossEntropyLoss()    #交叉熵损失函数，适用于多分类问题
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

#Training cycle
def train(epoch):
    model.train()
    total_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()    #梯度清零，清零的是上一轮的梯度值，避免累加

        #forward + backward + update
        outputs = model(inputs)
        loss = criterion(outputs, labels)    
        loss.backward()    
        optimizer.step()

        total_loss += loss.item()
    print(f'Epoch {epoch + 1}, Loss: {total_loss / len(train_loader):.3f}')

def test():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f'Test Accuracy: {100 * correct / total:.2f}%')

if __name__ == '__main__':
    for epoch in range(10):
        train(epoch)
        test()