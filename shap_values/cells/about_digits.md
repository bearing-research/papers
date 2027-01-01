## Turn an 8 into a 3

Which pixels make this an 8 and not a 3? Ask each method, make the ones it names black, a fifth of
the picture at most, and see how far the network changes its mind. A better explanation changes it
more.

Kernel SHAP and LIME ask the network 50,000 questions for each picture. **DeepLIFT** goes back
through it once, and shares out what each layer changed against a black picture. Its later version
averages two orders at the dense layer, which brings it nearer to Shapley's values. Three networks
of the paper's shape learn to read digits here, since the paper's own is not at hand.
