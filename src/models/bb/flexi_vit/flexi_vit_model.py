import timm


def flexi_vit_tiny(model_name='flexivit_small.1200ep_in1k', pretrained=False, **kwargs):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, )
    return model