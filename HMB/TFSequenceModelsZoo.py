r'''
Helper module of the HMB Helpers Package covering tf sequence models zoo.

'''

import numpy as np
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Bidirectional, BatchNormalization, Dense, Dropout


def CreateOptimizerByName(optimizerName, learningRate=0.001):
  r'''
  Build a Keras optimizer instance from a name string and a learning rate.

  Thin re-export of :func:`HMB.TFHelper.CreateOptimizerByName`, the canonical
  name-string optimizer factory of the package, so callers of the sequence
  zoo can resolve their optimizer without a second import. The factory
  accepts the seven common optimizer names ("adam", "sgd", "rmsprop",
  "adagrad", "adadelta", "adamax", "nadam", case-insensitive) and falls back
  to Adam for unknown names.

  Parameters:
    optimizerName (str): Optimizer name (case-insensitive).
    learningRate (float, optional): Optimizer learning rate.
      Default is 0.001.

  Returns:
    tensorflow.keras.optimizers.Optimizer: A fresh optimizer instance.

  Examples
  --------
  .. code-block:: python

    from HMB.TFSequenceModelsZoo import CreateOptimizerByName

    # Build optimizers from configuration strings.
    print(CreateOptimizerByName("adam").__class__.__name__)     # Adam.
    print(CreateOptimizerByName("RMSprop", 0.01).__class__.__name__)  # RMSprop.

  '''

  # Delegate to the canonical factory of TFHelper.
  from HMB.TFHelper import CreateOptimizerByName as _CanonicalFactory
  # Return the canonical factory's instance.
  return _CanonicalFactory(optimizerName, learningRate=learningRate)


def CreateSequenceModel(inputShape, numClasses, cellType="BiLSTM", units=64, dropout=0.5, denseUnits=128,
                        activation="relu", optimizer="adam", learningRate=0.001, bidirectional=True):
  r'''
  Build a recurrent (LSTM/GRU/BiLSTM/SimpleRNN) sequence classifier.

  The stack processes windowed multivariate signals of shape (steps, features)
  with two recurrent layers (bidirectional when requested), interleaved with
  dropout and batch normalization, and closes with a dense-plus-softmax head.
  This fills the package's TensorFlow-side sequence gap: until now the
  package contained no recurrent models in either framework.

  Parameters:
    inputShape (tuple): Shape of one input window, (steps, features).
    numClasses (int): Number of output classes.
    cellType (str, optional): "LSTM", "GRU", "BiLSTM", or "SimpleRNN".
      Default is "BiLSTM".
    units (int, optional): Width of the recurrent hidden states.
      Default is 64.
    dropout (float, optional): Dropout rate between layers.
      Default is 0.5.
    denseUnits (int, optional): Width of the pre-classification dense layer.
      Default is 128.
    activation (str, optional): Activation of the dense layer.
      Default is "relu".
    optimizer (str, optional): Optimizer name string (see
      :func:`CreateOptimizerByName`). Default is "adam".
    learningRate (float, optional): Optimizer learning rate.
      Default is 0.001.
    bidirectional (bool, optional): Process windows in both temporal
      directions (ignored for "SimpleRNN"). Default is True.

  Returns:
    tensorflow.keras.Model: The compiled sequence classifier
    (sparse-categorical-crossentropy loss, accuracy metric).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFSequenceModelsZoo import CreateSequenceModel

    # A windowed 6-sensor signal of 30 steps, 3 classes.
    model = CreateSequenceModel(inputShape=(30, 6), numClasses=3, cellType="BiLSTM")
    print(model.output_shape)  # (None, 3).
    print(model.predict(np.zeros((2, 30, 6)), verbose=0).shape)  # (2, 3).

  '''

  # Resolve the recurrent cell class.
  cellKey = str(cellType).strip().upper()
  # Select the cell class by name.
  if (cellKey in ("BILSTM", "LSTM")):
    # Select the LSTM cell.
    cellCls = LSTM
  elif (cellKey == "GRU"):
    # Select the GRU cell.
    cellCls = GRU
  else:
    # Fall back to the simple recurrent cell.
    cellCls = SimpleRNN
  # Force unidirectional processing for SimpleRNN.
  useBidirectional = bidirectional if (cellKey != "SIMPLERNN") else False
  # Force bidirectional processing for the BiLSTM family.
  if (cellKey == "BILSTM"):
    # Enable the bidirectional wrapper.
    useBidirectional = True
  # Define the input layer of one window.
  inputs = Input(shape=inputShape)
  # Build the first recurrent layer (returning the full sequence).
  firstLayer = cellCls(units, return_sequences=True)
  # Wrap the first layer bidirectionally when requested.
  firstWrapped = Bidirectional(firstLayer, name="Recurrent1") if (useBidirectional) else firstLayer
  # Apply the first recurrent layer.
  x = firstWrapped(inputs)
  # Apply dropout.
  x = Dropout(dropout)(x)
  # Normalize the batch statistics.
  x = BatchNormalization()(x)
  # Build the second recurrent layer (returning the final state).
  secondLayer = cellCls(units, return_sequences=False)
  # Wrap the second layer bidirectionally when requested.
  secondWrapped = Bidirectional(secondLayer, name="Recurrent2") if (useBidirectional) else secondLayer
  # Apply the second recurrent layer.
  x = secondWrapped(x)
  # Apply dropout.
  x = Dropout(dropout)(x)
  # Normalize the batch statistics.
  x = BatchNormalization()(x)
  # Apply the dense layer.
  x = Dense(denseUnits, activation=activation)(x)
  # Apply dropout.
  x = Dropout(dropout)(x)
  # Apply the softmax classification head.
  outputs = Dense(numClasses, activation="softmax")(x)
  # Assemble the model.
  model = Model(inputs=inputs, outputs=outputs, name=f"{cellKey}SequenceClassifier")
  # Resolve the optimizer.
  optimizerInstance = CreateOptimizerByName(optimizer, learningRate)
  # Compile the model with the sparse categorical loss.
  model.compile(loss="sparse_categorical_crossentropy", optimizer=optimizerInstance, metrics=["accuracy"])
  # Return the compiled model.
  return model


def ListAvailableSequenceCells():
  r'''
  List the recurrent cell types accepted by :func:`CreateSequenceModel`.

  Returns:
    list: Sorted cell-type names.

  Examples
  --------
  .. code-block:: python

    from HMB.TFSequenceModelsZoo import ListAvailableSequenceCells

    # List the recurrent cell types accepted by :func:`CreateSequenceModel`.
    result = ListAvailableSequenceCells()
    print(result)

  '''

  # Keep in sync with CreateSequenceModel's cell dispatch.
  return sorted(["LSTM", "GRU", "BiLSTM", "SimpleRNN"])


if (__name__ == "__main__"):
  # Run a compact validation of every cell type.
  print("TFSequenceModelsZoo validation...")
  # Iterate over the available cell types.
  for cell in ListAvailableSequenceCells():
    # Build a small model of the cell.
    model = CreateSequenceModel(inputShape=(10, 3), numClasses=2, cellType=cell)
    # Probe the forward pass.
    out = model.predict(np.zeros((2, 10, 3)), verbose=0)
    # Report the probe result.
    print(f"{cell}: output {out.shape}")
  print("TFSequenceModelsZoo validation complete.")
