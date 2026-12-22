function [OutputBeta, OutputLogPosterior, Accepted] = ...
    MH_iteration(InputBeta, InputLogPosterior, X, y, m0, v0, sigma2, proposalSD)

ProposedBeta = InputBeta + proposalSD * randn(length(InputBeta),1);

ProposedLogPosterior = ...
    -0.5 * (ProposedBeta-m0)' * (v0 \ (ProposedBeta-m0)) ...
    -0.5/sigma2 * sum((y-X*ProposedBeta).^2);

AcceptProb = min(1, exp(ProposedLogPosterior-InputLogPosterior));

Accepted = false;

if rand <= AcceptProb

    OutputBeta = ProposedBeta;
    OutputLogPosterior = ProposedLogPosterior;
    Accepted = true;

else

    OutputBeta = InputBeta;
    OutputLogPosterior = InputLogPosterior;

end

end