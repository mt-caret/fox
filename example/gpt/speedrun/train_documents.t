Each split contains 16 prediction slots. The two counts differ because
training has three BOS labels and validation has two.

  $ ./train_documents.exe
  next-token targets train=13 validation=14
  initial validation loss 1.333
  after 8 updates validation loss 0.976
