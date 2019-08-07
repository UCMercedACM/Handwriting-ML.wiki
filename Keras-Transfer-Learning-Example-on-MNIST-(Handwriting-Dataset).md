# An annotated Keras example that recognizes characters from 0-9 (train 0-4, then transfer learning on 5-9)
## the model is saved, and a separate file is used to test the model 

```python
from __future__ import print_function

import datetime
import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D
from keras import backend as K

now = datetime.datetime.now

# batch < train set = less memory, faster training
# batch > train set = less accurate gradient estimation
batch_size = 128 

#MNIST is digits 0-9, we train on 0-4, 
# and use transfer learning on 5-9
num_classes = 5

#train for 5 epochs (5 entire passes through the dataset)
epochs = 5

#MNIST input image dimmensions
img_rows, img_cols = 28, 28

#number of convolutional filters
filters = 32

#size of convolutional filters
kernel_size = 3

#size of pooling area (max pooling)
pool_size = 2

#dataset is grayscale, therefore one channel (RGB has 3 channels)
if K.image_data_format() == 'channels_first':
	input_shape =(1, img_rows, img_cols)
else:
	input_shape =(img_rows, img_cols, 1)

def train_model(model, train, test, num_classes):

	#preparing input
	x_train = train[0].reshape((train[0].shape[0],) + input_shape)
	x_test = test[0].reshape((test[0].shape[0],) + input_shape)
	x_train = x_train.astype('float32')
	x_test = x_test.astype('float32')

	#ensure values are between [0,1]
	x_train /= 255
	x_test /= 255
	
	print('x_train shape:', x_train.shape)
	print(x_train.shape[0], 'train samples')
	print(x_test.shape[0], 'test samples')

	# `to_categorical` converts this into a binary matrix representation with as many
	# columns as there are classes. The number of rows
	# stays the same.
	y_train = keras.utils.to_categorical(train[1], num_classes)
	y_test = keras.utils.to_categorical(test[1], num_classes)
	
	model.compile(loss='categorical_crossentropy', optimizer='adadelta', metrics=['accuracy'])

	t = now()

	#fit() trains the model, 
	#	x = training data, y = training labels
	#	verbose= {0 = silent, 1 = progress bar, 2 = one line per epoch}
	#	validation_data={tuple on which to evaluate the loss and any model metrics}
	model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1, validation_data=(x_test,y_test))

	print('Training time: %s' % (now()-t))

	#evaluate() returns loss value and metrics, computation is done in batches	
	#	model.metrics_names() will give labels for outputs
	score = model.evaluate(x_test, y_test, verbose=1)
	print('Test score:', score[0])
	print('Test accuracy', score[1])

#loading the data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

#create 2 datasets [0-4] and [5-9]
x_train_lt5 = x_train[y_train < 5]
y_train_lt5 = y_train[y_train < 5]
x_test_lt5 = x_test[y_test < 5]
y_test_lt5 = y_test[y_test < 5]

x_train_gte5 = x_train[y_train >= 5]
y_train_gte5 = y_train[y_train >= 5] - 5
x_test_gte5 = x_test[y_test >= 5]
y_test_gte5 = y_test[y_test >= 5] - 5

#convolution, feature mapping
feature_layers = [
	Conv2D(filters, kernel_size, padding='valid', input_shape=input_shape),
	Activation('relu'),
	Conv2D(filters, kernel_size),
	Activation('relu'),
	MaxPooling2D(pool_size=pool_size),
	Dropout(0.25),
	Flatten(),
]

#fully connected, classifying
classification_layers = [
	Dense(128),
	Activation('relu'),
	Dropout(0.5), #forgot this and somehow it messed up input size?
	Dense(num_classes),
	Activation('softmax')
]

#combine all layers
model = Sequential(feature_layers + classification_layers)

train_model(model, (x_train_lt5, y_train_lt5), (x_test_lt5, y_test_lt5), num_classes)
model.save('./models/lt5.h5') #save model trained on 0-4

#freeze feature layers, and rebuild model
for l in feature_layers:
	l.trainable = False

train_model(model, (x_train_gte5, y_train_gte5), (x_test_gte5, y_test_gte5), num_classes)
model.save('./models/gte5.h5') #save model trained after trained on 5-9

```

## Testing the saved model
directory paths will be different

```python
import keras

from keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
from keras.preprocessing import image

#load models, and test images from directory
lt5 = load_model('./models/lt5.h5')
gte5 = load_model('./models/gte5.h5')

#display model information
#lt5.summary()
#gte5.summary()

from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

import cv2
import numpy as np

image_path = './test_images/'
image_name = 'three_black.png'
image = image_path + image_name

test = cv2.imread(image, 0)
test = cv2.resize(test, (28,28))
test = np.reshape(test, [1,28,28,1])


#display test image in a window that closes upon pressing waitKey()
# cv2.imshow('test', test)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

score = lt5.predict_classes(test)
print(score)
score = gte5.predict_classes(test)
print(score)

```