'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from code.base_class.method import method
from code.utils import get_device
from code.CNN_code.Evaluate_Accuracy import Evaluate_Accuracy
import torch
from torch import nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
import pickle

class Method_CNN_ORL(method, nn.Module):
    data = None
    # it defines the max rounds to train the model
    max_epoch = 20
    # it defines the learning rate for gradient descent based optimizer for model learning
    learning_rate = 9e-4
    device = get_device(allow_mps=True)
    # image: 112*92
    # o = (112 + 2*2 - 5)/1 + 1 = 112

    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.convolution_layer_1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5, padding=2)
        # check here for nn.ReLU doc: https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html
        self.activation_func_1 = nn.ReLU()
        self.pool_1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # activation shape: (112/2, 92/2) = (56, 46, 64)

        self.convolution_layer_2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        # check here for nn.ReLU doc: https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html
        self.activation_func_2 = nn.ReLU()
        self.pool_2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # activation shape: (56/2, 46/2) = (28, 23, 128)

        self.fc_layer_1 = nn.Linear(28*23*128, 1024)
        self.activation_func_3 = nn.ReLU()
        self.fc_layer_2 = nn.Linear(1024, 40)
        # check here for nn.Softmax doc: https://pytorch.org/docs/stable/generated/torch.nn.Softmax.html
        self.activation_func_4 = nn.Softmax(dim=1)  # unused: forward() returns logits for CrossEntropyLoss
        self.to(self.device)


    # it defines the forward propagation function for input x
    # this function will calculate the output layer by layer

    def forward(self, x):
        '''Forward propagation'''
        # hidden layer embeddings
        x = self.activation_func_1(self.convolution_layer_1(x))
        x = self.pool_1(x)
        x = self.activation_func_2(self.convolution_layer_2(x))
        x = self.pool_2(x)
        # flattens the tensor before going to fully connected layer
        x = x.view(-1, 28*23*128)
        x = self.activation_func_3(self.fc_layer_1(x))
        y_pred = self.fc_layer_2(x)
        return y_pred

    # backward error propagation will be implemented by pytorch automatically
    # so we don't need to define the error backpropagation function here

    def train(self, X, y):
        # check here for the torch.optim doc: https://pytorch.org/docs/stable/optim.html
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        # check here for the nn.CrossEntropyLoss doc: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        loss_function = nn.CrossEntropyLoss()
        # for training accuracy investigation purpose
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')
        self.writer = SummaryWriter()
        #self.curr_batch = 0
        X = X.transpose(0,3,2,1)
        nn.Module.train(self, True)
        X_tensor = self._to_tensor(X)
        y_true = torch.as_tensor(y, dtype=torch.long, device=self.device)
        # it will be an iterative gradient updating process
        # we don't do mini-batch, we use the whole input as one batch
        # you can try to split X and y into smaller-sized batches by yourself
        for epoch in range(self.max_epoch): # you can do an early stop if self.max_epoch is too much...
            #for batch_x, batch_y in zip(np.split(X, len(X) / 50), np.split(y, len(y) / 50)):
                # print(batch_x[0],batch_y[0])
            y_pred = self.forward(X_tensor)
            train_loss = loss_function(y_pred, y_true)
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
                #self.curr_batch += 1
            # Plot
            accuracy_evaluator.data = {'true_y': y, 'pred_y': y_pred.max(1)[1].cpu()}
            accuracy = accuracy_evaluator.evaluate()
            self.writer.add_scalar('Loss', train_loss.item(), epoch)
            self.writer.add_scalar('Accuracy', accuracy, epoch)

                # print('Epoch:', epoch, 'Accuracy:', accuracy, 'Loss:', train_loss.item())
                #if self.curr_batch % 50 == 0:
                #    print('Batch:', self.curr_batch, 'Accuracy:', accuracy, 'Loss:', train_loss.item())
            if epoch % 1 == 0:
                #y_pred = self.forward(torch.FloatTensor(X))
                #y_true = torch.LongTensor(y)
                #train_loss = loss_function(y_pred, y_true)
                #accuracy_evaluator.data = {'true_y': y_true, 'pred_y': y_pred.max(1)[1]}
                print('Epoch:', epoch, 'Accuracy:', accuracy_evaluator.evaluate(), 'Loss:', train_loss.item())
    
    def _to_tensor(self, batch):
        # raw pixels are uint8 in [0, 255]; scale to [0, 1]
        return torch.as_tensor(np.asarray(batch), dtype=torch.float32, device=self.device) / 255.0

    @torch.no_grad()
    def predict(self, X, batch_size=100):
        nn.Module.train(self, False)  # inference mode (this class overrides train(), so self.eval() would break)
        X = np.asarray(X)
        output = []
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size]
            batch = batch.transpose(0, 3, 2, 1)
            output.append(self.forward(self._to_tensor(batch)).max(1)[1].cpu().numpy())
        return np.concatenate(output)

    def test(self, X):
        return self.predict(X)

    def train_metric(self):
        y = self.data['train']['y']
        output = self.predict(self.data['train']['X'])
        print('training dataset score:')
        print("Accuracy-Score:", accuracy_score(y, output))
        print("Precision-Score:", precision_score(y, output, average='weighted'))
        print("Recall-Score:", recall_score(y, output, average='weighted'))
        print("F1-Score:", f1_score(y, output, average='weighted'))
        f = open('../../result/CNN_result/CNN_ORL_' + 'prediction_result' + '_Train', 'wb')
        pickle.dump({'pred_y': output, 'true_y': y}, f)
        f.close()
        return 0

    def run(self):
        print('method running...')
        print('--start training...')
        print(self.data['train']['X'].shape)
        self.train(self.data['train']['X'], self.data['train']['y'])
        print('--start testing...')
        self.train_metric()
        pred_y = self.test(self.data['test']['X'])
        return {'pred_y': pred_y, 'true_y': self.data['test']['y']}
