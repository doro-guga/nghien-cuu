%% Load Train
clear
adjacencytrain = load('<LOCAL_PATH>');
featuredataT = load('<LOCAL_PATH>');
Ttrain = load('<LOCAL_PATH>');
%Ttrain = readtable('<LOCAL_PATH>');
%Ttrain.Var1 = [];
%Ttrain = table2array(Ttrain);

%adjacencytrain.adjacency = adjacencytrain.adjacency(:, :, 1:500);
%featuredataT.features = featuredataT.features(:, :, 1:500);
%Ttrain.TTrain = Ttrain.TTrain(1:500,:);

featuresTrain = arrayDatastore(featuredataT.features,IterationDimension=3);
adjacencyTrain = arrayDatastore(adjacencytrain.adjacency,IterationDimension=3);
targetTrain = arrayDatastore(Ttrain.TTrain);
%targetTrain = arrayDatastore(Ttrain);

dsTrain = combine(featuresTrain,adjacencyTrain,targetTrain);

% %%
data = readall(dsTrain);
% %%
% save('<LOCAL_PATH>','data');
% %%
% data = load('<LOCAL_PATH>');
% data = data.data;
%% Load Val and convert Val
%adjacencyval = load('<LOCAL_PATH>');
%featuredataV = load('<LOCAL_PATH>');
%TValidation = load('<LOCAL_PATH>');

%Combine
%featuresValidation = arrayDatastore(featuredataV,IterationDimension=3);
%adjacencyValidation = arrayDatastore(adjacencyval,IterationDimension=3);


%dsValidation = combine(featuresValidation,adjacencyValidation);

%% Initialize Model Parameters

%Create a structure to contain the number of heads for the attention operations.
numHeads = struct;

%Specify 3 heads for the first and second attention operations. Specify 5 heads for the third attention operation.
numHeads.attn1 = 3;
numHeads.attn2 = 3; % chon so sao cho Hidden map chia het la duoc ( Tru layer cuoi)
numHeads.attn3 = 5;

%Create a structure to contain the learnable parameters for the model.
initparameters = struct;

%%
target = readtable('<LOCAL_PATH>');
% target.Var1 = [];
classNames = unique(target.cancer_type);
%% Initialize the weights of the first attention operation to have an output size of 96. The input size is the number of channels of the input feature data.

numInputFeatures = size(featuredataT.features,2);
%numHiddenFeatureMaps = 96;
numHiddenFeatureMaps = 96;
numClasses = numel(classNames);
%numClasses = 1;

sz = [numInputFeatures numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numInputFeatures;

initparameters.attn1.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
initparameters.attn1.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

%% Initialize the weights of the second attention operation to have the same output size as the previous multiply operation. The input size is the output size of the previous attention operation.

sz = [numHiddenFeatureMaps numHiddenFeatureMaps];
numOut = numHiddenFeatureMaps;
numIn = numHiddenFeatureMaps;

initparameters.attn2.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
initparameters.attn2.weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut);

%% Initialize the weights of the third attention operation to have an output size matching the number of classes. The input size is the output size of the previous attention operation.

numOutputFeatureMaps = numHeads.attn3*numClasses;

sz = [numHiddenFeatureMaps numOutputFeatureMaps];
numOut = numClasses;
numIn = numHiddenFeatureMaps;
initparameters.attn3.weights.linearWeights = initializeGlorot(sz,numOut,numIn);
initparameters.attn3.weights.attentionWeights = initializeGlorot([numOutputFeatureMaps 2],1,2*numOut);

%% View the parameters structure.

disp(initparameters)
disp(initparameters.attn1.weights)
disp(initparameters.attn2.weights)
disp(initparameters.attn3.weights)

%% Define mbq for train
% Define in each loop fo 5-fold CVs
%mbq = minibatchqueue(dsTrain,4, ...
%    MiniBatchSize=miniBatchSize, ...
%    PartialMiniBatch="discard", ...
%    MiniBatchFcn=@preprocessMiniBatch4, ...
%    OutputCast="double", ...
%    OutputAsDlarray=[1 0 0 0], ...
%    OutputEnvironment = ["cpu" "cpu" "cpu" "cpu"]);

%% Next value
%dsValidation.UnderlyingDatastores{1}.ReadSize = miniBatchSize;
%dsValidation.UnderlyingDatastores{2}.ReadSize = miniBatchSize;

%Initialize the parameters for Adam optimizer.

%trailingAvg = [];
%trailingAvgSq = [];

% Determine the number of samples in the combinedDatastore
numSamples = 220576;
numFolds = 5;

y = target{:,:};

% Split data into training and validation sets
cv = cvpartition(y, 'KFold', numFolds,'Stratify',true);

miniBatchSize = 32;

%%
allData = data;
%%
doTraining = true;

% Initialize the best validation loss, best learning rate, and best parameters
bestParametersPerFold = cell(numFolds, 1);
conf_matrix_All_Folds = zeros(numClasses, numClasses,numFolds);

if doTraining
    % Initialize learning rate values for tuning
    %learnRates = [0.001, 0,003, 0.01, 0.03]; % Example values, adjust as needed
    learnRates = 0.01; 
    numRates = numel(learnRates);
    
    % Initialize hidden feature map values for tuning
    hiddenFeatureMaps = 96; % Example values, adjust as needed
    numMaps = numel(hiddenFeatureMaps);

    % Initialize number of epochs values for tuning
    numEpochsList = 5; % Example values, adjust as needed
    numEpochs = numel(numEpochsList);

    % Initialize arrays to store results
    %allParameters = cell(numRates, numMaps, numEpochs);
    allValidationLosses = zeros(numRates, numMaps, numEpochs, numFolds);
    
    % Loop over each learning rate
    for rateIdx = 1:numRates
        learnRate = learnRates(rateIdx);
        
        % Loop over each hidden feature map
        for mapIdx = 1:numMaps
            hiddenFeatureMap = hiddenFeatureMaps(mapIdx);

            % Loop over each number of epochs
            for epochIdx = 1:numEpochs
                numEpoch = numEpochsList(epochIdx);

                %for fold = 1:numFolds
                for fold = 1:1

                    minlossfold = inf;

                    % Initialize the training progress plot.
                    figure
                    C = colororder;
                    
                    lineLossTrain = animatedline(Color=C(2,:));
                    lineLossValidation = animatedline( ...
                        LineStyle="--", ...
                        Marker="o", ...
                        MarkerFaceColor="black");
                    ylim([0 inf])
                    xlabel("Iteration")
                    ylabel("Loss")
                    grid on
                
                    iteration = 0;
                    start = tic;

                    % para

                    parameters = initparameters;
                    
                    validationFrequency = 200;

                    averagelossfold = [];

                    %disp('Fold: ' + fold);
                    %disp('-------------------------------');
                    % Initialize cell array to store validation losses for each chunk

                    bestValidationLoss = inf;

                    % Initialize confusion matrix for this fold
                    conf_matrix_each_fold = zeros(numClasses, numClasses);

                    % Adam Para
                    trailingAvg = [];
                    trailingAvgSq = [];

                    trainingIdx = training(cv, fold);

                    % Get the validation indices for the current fold
                    validationIdx = test(cv, fold);

                    %reset(dsTrain);

                    % Initialize a cell array to store the selected data for each column
                    TrainDataFold = cell(1, size(allData, 2));

                    % Select the data for each column using the indices from trainingIdx
                    for col = 1:size(allData, 2)
                        TrainDataFold{col} = allData(trainingIdx(:, 1), col);
                    end

                    % Convert the cell array to a 3D array
                    FeatureArrayFoldTrain = cell2mat(TrainDataFold{1}');

                    % Permute the dimensions to rearrange the array to 41x1x3200
                    FeatureArrayFoldTrain = permute(FeatureArrayFoldTrain, [1, 3, 2]);

                    % Convert the cell array to a 3D array
                    AdjacencyArrayFoldTrain = cat(3, TrainDataFold{2}{:});

                    % Convert the cell array to a 3200x5 double array
                    TArrayFoldTrain = cell2mat(TrainDataFold{3});
                    TArrayFoldTrain = reshape(TArrayFoldTrain, [], 2);

                    % Define the number of samples
                    fTFoldTrain = arrayDatastore(FeatureArrayFoldTrain, IterationDimension=3);
                    aTFoldTrain = arrayDatastore(AdjacencyArrayFoldTrain, IterationDimension=3);
                    tTFoldTrain = arrayDatastore(TArrayFoldTrain);

                    TrainDataFoldDs = combine(fTFoldTrain, aTFoldTrain, tTFoldTrain);

                    % Extract validation for this fold
                    ValDataFold = cell(1, size(allData, 2));

                    % Select the data for each column using the indices from trainingIdx
                    for col = 1:size(allData, 2)
                        ValDataFold{col} = allData(validationIdx(:, 1), col);
                    end

                    % Convert the cell array to a 3D array
                    FeatureArrayFoldVal = cell2mat(ValDataFold{1}');

                    % Permute the dimensions to rearrange the array to 41x1x3200
                    FeatureArrayFoldVal = permute(FeatureArrayFoldVal, [1, 3, 2]);

                    [numRowsFVal, numColsFVal, numSamplesFVal] = size(FeatureArrayFoldVal);

                    % Initialize the struct
                    FeatureArrayFoldValStruct = struct('features', zeros(numRowsFVal, numColsFVal, numSamplesFVal));

                    % Assign the data to the struct field
                    FeatureArrayFoldValStruct.features = FeatureArrayFoldVal;

                    % Convert the cell array to a 3D array
                    AdjacencyArrayFoldVal = cat(3, ValDataFold{2}{:});

                    [numRowsAVal, numColsAVal, numSamplesAVal] = size(AdjacencyArrayFoldVal);

                    % Initialize the struct
                    AdjacencyArrayFoldValStruct = struct('adjacency', zeros(numRowsAVal, numColsAVal, numSamplesAVal));

                    % Assign the data to the struct field
                    AdjacencyArrayFoldValStruct.adjacency = AdjacencyArrayFoldVal;

                    % Convert the cell array to a 3200x5 double array
                    TArrayFoldVal = cell2mat(ValDataFold{3});
                    TArrayFoldVal = reshape(TArrayFoldVal, [], 2);

                    % Define the number of samples
                    fTFoldVal = arrayDatastore(FeatureArrayFoldValStruct.features, IterationDimension=3);
                    aTFoldVal = arrayDatastore(AdjacencyArrayFoldValStruct.adjacency, IterationDimension=3);

                    ValDataFoldDs = combine(fTFoldVal, aTFoldVal);

                    ValDataFoldDs.UnderlyingDatastores{1}.ReadSize = miniBatchSize;
                    ValDataFoldDs.UnderlyingDatastores{2}.ReadSize = miniBatchSize;

                    % Create mbq for training
                    mbq = minibatchqueue(TrainDataFoldDs, 4, ...
                        MiniBatchSize=miniBatchSize, ...
                        PartialMiniBatch="discard", ...
                        MiniBatchFcn=@preprocessMiniBatch4Full, ...
                        OutputCast="double", ...
                        OutputAsDlarray=[1 0 0 0], ...
                        OutputEnvironment=["cpu" "cpu" "cpu" "cpu"]);

                    % Initialize parameters for this learning rate
                    %parameters = initializeParameters(); % You need to define this function

                    % Loop over epochs.
                    for epoch = 1:numEpoch

                        % Shuffle data.
                        shuffle(mbq);

                        while hasdata(mbq)
                            iteration = iteration + 1;

                            % Read mini-batches of data.
                            [XTrain, ATrain, numNodes, TTrain] = next(mbq);

                            % Evaluate the model loss and gradients using dlfeval and the
                            % modelLoss function.
                            [loss, gradients, Y] = dlfeval(@modelLoss, parameters, XTrain, ATrain, numNodes, TTrain, numHeads);

                            % Update the network parameters using the Adam optimizer.
                            [parameters, trailingAvg, trailingAvgSq] = adamupdate(parameters, gradients, ...
                                trailingAvg, trailingAvgSq, iteration, learnRate);
                            
                            % Display the training progress.
                            D = duration(0,0,toc(start),Format="hh:mm:ss");
                            title("Epoch: " + epoch + ", Elapsed: " + string(D))
                            loss = double(loss);
                            addpoints(lineLossTrain,iteration,loss)
                            drawnow

                            if iteration == 1 || mod(iteration,validationFrequency) == 0
                                % Calculate validation loss for each fold
                                YValidation = modelPredictions(parameters, ValDataFoldDs, numHeads);
                                lossValidation = crossentropy(YValidation, TArrayFoldVal, ClassificationMode="single-label", DataFormat="BC");
                                lossValidation = double(lossValidation);

                                addpoints(lineLossValidation,iteration,lossValidation)
                                drawnow
                                                                
                                averagelossfold = [averagelossfold,lossValidation];
                            
                                %if lossValidation < minlossfold
                                %    threshold = 0.5;

                                %    minlossfold = lossValidation;

                                %    conf_matrix_each_fold = zeros(2, 2); % Initialize confusion matrix for binary classification

                                    % Confusion Matrix for each fold
                                %    for i = 1:size(YValidation, 1)
                                %        predicted_class = YValidation(i) > threshold; % Predicted class based on threshold
                                %        true_class = TArrayFoldVal(i); % True class label
                                    
                                        % Update confusion matrix
                                 %       if true_class == 1
                                 %           if predicted_class == 1
                                                % True positive (TP)
                                 %               conf_matrix_each_fold(1, 1) = conf_matrix_each_fold(1, 1) + 1;
                                %            else
                                                % False negative (FN)
                                  %              conf_matrix_each_fold(2, 1) = conf_matrix_each_fold(2, 1) + 1;
                                  %          end
                                  %      else
                                   %         if predicted_class == 1
                                   %             % False positive (FP)
                                    %            conf_matrix_each_fold(1, 2) = conf_matrix_each_fold(1, 2) + 1;
                                   %         else
                                  %              % True negative (TN)
                                   %             conf_matrix_each_fold(2, 2) = conf_matrix_each_fold(2, 2) + 1;
                                  %          end
                                    %    end
                                   % end


                                end
                            end
                        end
                    end
                    

                    % Save into the overall variables
                    conf_matrix_All_Folds(:,:,fold) = conf_matrix_each_fold;

                    averagelossfold = min(averagelossfold);
                    disp(['LossValidation of Fold: ', num2str(fold), ' is ', num2str(averagelossfold)]);
                    disp('-------------------------------');

                    
                   %bestParametersPerFold{fold} = parameters;

                 
                    % Store the validation loss
                    %allValidationLosses(rateIdx, mapIdx, epochIdx, fold) = averagelossfold;
                end
            end
        end
    end


%% compute
lossgroup = min(averagelossfold);
save('<LOCAL_PATH>','lossgroup');
%%
    %[minLoss] = min(allValidationLosses(:));
    save('Confusion_matrix_Validation_layer_1_full_DP.mat','conf_matrix_All_Folds');
    % Acc hien tai la 90.428; tpr = 58.32, pre = 56.374
%%
    % Tim thu cong dua vao minloss ma tra
    % allValidationLosses = zeros(numRates, numMaps, numEpochs, numFolds);
    bestParameters = bestParametersPerFold{1};
    bestLearningRate = 0.01;
    bestHiddenFeatureMap = 96;
    bestNumEpochs = 50;
    bestFold = 1;

    % Save the best trained model and hyperparameters
    %bestParameters = allParameters(bestRateIdx, bestMapIdx, bestEpochIdx);
    %save("best_trained_parameters.mat", "bestParameters");
    save("best_trained_parameters_(weights).mat", "bestParameters");
    %save("best_trained_hyperparameters.mat", "bestLearningRate", "bestHiddenFeatureMap", "bestNumEpochs");



