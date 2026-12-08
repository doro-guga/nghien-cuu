function outFeatures = globalAveragePool(inFeatures,numNodes)

numGraphs = numel(numNodes);
numFeatures = size(inFeatures, 2);
outFeatures = zeros(numGraphs,numFeatures,"like",inFeatures);

startIdx = 1;
for i = 1:numGraphs
    endIdx = min(startIdx + numNodes(i) - 1, size(inFeatures, 1)); % Ensure endIdx doesn't exceed matrix size
    idx = startIdx:endIdx;
    if ~isempty(idx)
        outFeatures(i,:) = mean(inFeatures(idx,:), 1);
    end
    startIdx = endIdx + 1;
end

end