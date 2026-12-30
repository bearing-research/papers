# @name Read 29 more tables
# @fetch more_aloi https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/1_ALOI.npz
# @fetch more_campaign https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/5_campaign.npz
# @fetch more_cardio https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/6_cardio.npz
# @fetch more_cardiotocography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/7_Cardiotocography.npz
# @fetch more_fault https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/12_fault.npz
# @fetch more_glass https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/14_glass.npz
# @fetch more_hepatitis https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/15_Hepatitis.npz
# @fetch more_landsat https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/19_landsat.npz
# @fetch more_letter https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/20_letter.npz
# @fetch more_lymphography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/21_Lymphography.npz
# @fetch more_magic_gamma https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/22_magic.gamma.npz
# @fetch more_mnist https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/24_mnist.npz
# @fetch more_musk https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/25_musk.npz
# @fetch more_optdigits https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/26_optdigits.npz
# @fetch more_pageblocks https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/27_PageBlocks.npz
# @fetch more_pendigits https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/28_pendigits.npz
# @fetch more_satimage_2 https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/31_satimage-2.npz
# @fetch more_spambase https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/35_SpamBase.npz
# @fetch more_stamps https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/37_Stamps.npz
# @fetch more_thyroid https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/38_thyroid.npz
# @fetch more_vertebral https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/39_vertebral.npz
# @fetch more_vowels https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/40_vowels.npz
# @fetch more_waveform https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/41_Waveform.npz
# @fetch more_wbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/42_WBC.npz
# @fetch more_wdbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/43_WDBC.npz
# @fetch more_wilt https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/44_Wilt.npz
# @fetch more_wine https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/45_wine.npz
# @fetch more_wpbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/46_WPBC.npz
# @fetch more_yeast https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/47_yeast.npz
more_tables = {
    "ALOI": read(more_aloi),
    "campaign": read(more_campaign),
    "cardio": read(more_cardio),
    "Cardiotocography": read(more_cardiotocography),
    "fault": read(more_fault),
    "glass": read(more_glass),
    "Hepatitis": read(more_hepatitis),
    "landsat": read(more_landsat),
    "letter": read(more_letter),
    "Lymphography": read(more_lymphography),
    "magic.gamma": read(more_magic_gamma),
    "mnist": read(more_mnist),
    "musk": read(more_musk),
    "optdigits": read(more_optdigits),
    "PageBlocks": read(more_pageblocks),
    "pendigits": read(more_pendigits),
    "satimage-2": read(more_satimage_2),
    "SpamBase": read(more_spambase),
    "Stamps": read(more_stamps),
    "thyroid": read(more_thyroid),
    "vertebral": read(more_vertebral),
    "vowels": read(more_vowels),
    "Waveform": read(more_waveform),
    "WBC": read(more_wbc),
    "WDBC": read(more_wdbc),
    "Wilt": read(more_wilt),
    "wine": read(more_wine),
    "WPBC": read(more_wpbc),
    "yeast": read(more_yeast),
}
described(more_tables).round(2)
