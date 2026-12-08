function y = elu(x)

y = max(0, x) + (exp(min(0, x)) -1);

end