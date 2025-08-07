import torch 
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
import requests
import torch.optim.adam

# URL from Chrome
url = "https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/0e7a9b0a5d22642a06d3d5b9bcbad9890c8ee534/iris.csv"  # Replace with your actual URL

# Download the dataset
response = requests.get(url)
if response.status_code == 200:
    with open("iris.csv", "wb") as file:
        file.write(response.content)
    print("Dataset downloaded successfully.")
else:
    print(f"Failed to download dataset. Status code: {response.status_code}")


### we are using iris dataset that has 4 input features for sepal & petal :length and width 
#### we create 2 hidden layers and output layer with 3 iris species
### create a class that inherits nn.Module
class Model(nn.Module):
    def __init__(self , in_features=4, h1  =8 , h2 =9 , out_features = 3):
        super().__init__() # instantiate our nn.Module 
        self.fc1= nn.Linear(in_features,h1)
        self.fc2= nn.Linear(h1,h2)
        self.out = nn.Linear(h2 ,out_features)

    def forward(self ,x):
        x =F.relu(self.fc1(x))
        x=F.relu(self.fc2(x)) 
        x=self.out(x)
        return x   
    
torch.manual_seed(41)
model = Model()

my_df = pd.read_csv(url)
print(my_df.head())

my_df['species']=my_df['species'].replace('setosa' , 0.0)
my_df['species']=my_df['species'].replace('versicolor' , 1.0)
my_df['species']=my_df['species'].replace('virginica' , 2.0)

print(my_df.head())

##### Train Test Spit 
x = my_df.drop('species', axis=1)
y = my_df['species']

## convert to numpy arrays
x = x.values
y = y.values

from sklearn.model_selection import train_test_split
 #### train test split and convert x features and y labels to tensors
x_train , x_test ,y_train , y_test = train_test_split(x , y , test_size=0.2)

x_train = torch.FloatTensor(x_train)
x_test = torch.FloatTensor(x_test)

y_train = torch.LongTensor(y_train)
y_test=torch.LongTensor(y_test)

## set a criterion to measure the model error 
criterion = nn.CrossEntropyLoss()

### choose Adam optimizer and learning rate
optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)


############ TRAIN THE MODEL 
epochs = 100
losses = []
for i in range(epochs):
    # go forward , measure the losses and keep track 
    y_pred= model.forward(x_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.detach().numpy())
    if i%10 == 0:
        print(f'Epoch : {i} and Loss is : {loss}')
    ###### backpropogation to fine tune the weigghts and biases 
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


##### Plotting a graph
plt.plot(range(epochs), losses)
plt.ylabel('Loss/Error')
plt.xlabel('Epoch')
plt.show()

###### Evaluate model on test dataset
with torch.no_grad():  ####### basically turn off backpropogation'
    y_eval = model.forward(x_test)
    loss= criterion(y_eval, y_test)

correct = 0 
with torch.no_grad():
    for i , data in enumerate(x_test):
        y_val = model.forward(data)

        if y_test[i] == 0 :
            x = "setosa"
        if y_test[i] == 1:
            x = "versicolor"
        else:
            x = "virginica"    

        print(f' {i+1} .)  { str(y_val)}  \t  {y_test[i]}  \t {y_val.argmax().item()} ')  
        if y_val.argmax().item() == y_test[i]:
            correct +=1 
        print (f' we got {correct}  correct! ')          



#### Save our nn model
torch.save(model.state_dict(), 'my_iris_model.pt')

#### Load model & check if loaded coorectly

new_model = Model()
new_model.load_state_dict(torch.load('my_iris_model.pt'))

print(new_model.eval())

