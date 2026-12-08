function [features, adjacency, numNodes] = preprocessMiniBatchFull(featureData, adjacencyData)
    featureData = cat(3,featureData{:});
    adjacencyData = cat(3,adjacencyData{:});

    adjacency = sparse([]);
    features = [];
    numNodes = [];

    % Iterate over the third dimension of the data
    for i = 1:size(featureData, 3)

        % Create valid index based on non-zero elements
        %validIdx = any(currentFeatureData, 2);

        % Calculate the number of non-zero elements in the feature matrix
        numNodesInGraph = 15; %Doi subset thi phai doi lai so dinh tuong ung
        numNodes = [numNodes; numNodesInGraph];

        % Extract valid features for the current graph
        tmpFeatures = featureData(:, :, i);

        % Extract and update adjacency matrix based on valid indices
        tmpAdjacency = adjacencyData(:, :, i);

        % Adjacency value != 0 => 1; 0 => 0
        tmpAdjacency(tmpAdjacency ~= 0) = 1;

        % Adjust adjacency matrix (adding self-loops)
        tmpAdjacency = tmpAdjacency + eye(size(tmpAdjacency));   

        % Concatenate adjacency matrices
        adjacency = blkdiag(adjacency, tmpAdjacency);

        % Concatenate features
        features = [features; tmpFeatures];
    end
end
