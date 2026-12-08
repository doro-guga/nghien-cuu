function Y = modelPredictions(parameters,ds,numHeads)

Y = [];

reset(ds)

while hasdata(ds)

    data = read(ds);

    featureData = data(:,1);
    %featureData2 = featureData{1};
    %featureDataStruct = featureData2.features;

    adjacencyData = data(:,2);
    %adjacencyData2 = adjacencyData{1};
    %adjacencyDataStruct = adjacencyData2.adjacency;

    %[features,adjacency,numNodes] = preprocessMiniBatch(featureData,adjacencyData);
    [features,adjacency,numNodes] = preprocessMiniBatchFull(featureData,adjacencyData);

    X = dlarray(features);

    % Check lai output, dang sai do full 1
    minibatchPred = model(parameters,X,adjacency,numNodes,numHeads);
    %minibatchPred = Copy_of_model(parameters,X,adjacency,numNodes,numHeads);
    Y = [Y;minibatchPred];

    % Find the maximum probability value and its index for each row
    %[~, max_indices] = max(Y, [], 2);
    
    % Determine the number of classes
    %num_targets = size(Y, 2);
    
    % Initialize one-hot encoding matrix
    %onehot_targets = zeros(size(Y));
    
    % Update one-hot encoding matrix
    %for i = 1:numel(max_indices)
    %    onehot_targets(i, max_indices(i)) = 1;
    %end
    
    % Convert to dlarray
    %onehot_targets_dlarray = dlarray(onehot_targets, 'CB');

end

end