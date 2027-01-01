//! The papers argo's algorithms and basis sets come from, and which of them a calculation used.
//!
//! Code that puts the idea of a paper to work says so where it runs: `papers::used(&[Paper::HuYang2010])`. What
//! counts is what ran, also if its result was given up later: that it failed decided how the calculation went on.
//! Cost estimates mark nothing. Shared code marks its own papers, so they count for every route that takes it.
//!
//! A paper is here if its idea is in the code. Sets of test cases, tables of atomic radii, comparisons and ideas not
//! taken up are not: notes on some of these are in `docs/literature.jsonl`. The basis sets' papers depend on the
//! element and stand in the files (`data/basis/`, lines `# cite <DOI>: <elements>`).
//!
//! The DOIs were compared with title, authors and year at Crossref.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

macro_rules! papers {
    ($($name:ident = $doi:literal, $about:literal;)*) => {
        /// A paper, by its first authors and year.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Paper {
            $(#[doc = $about] $name,)*
        }

        impl Paper {
            pub const ALL: &[Paper] = &[$(Paper::$name),*];

            /// In lower case (DOIs do not depend on it).
            pub fn doi(self) -> &'static str {
                match self { $(Paper::$name => $doi,)* }
            }

            /// What argo takes from it.
            pub fn about(self) -> &'static str {
                match self { $(Paper::$name => $about,)* }
            }
        }
    };
}

papers! {
    // Hartree-Fock.
    Roothaan1951 = "10.1103/revmodphys.23.69", "Hartree-Fock equations in a basis set, closed shells";
    Hall1951 = "10.1098/rspa.1951.0048", "Hartree-Fock equations in a basis set, closed shells";
    PopleNesbet1954 = "10.1063/1.1740120", "unrestricted Hartree-Fock";
    Roothaan1960 = "10.1103/revmodphys.32.179", "restricted open-shell Hartree-Fock";
    Lowdin1970 = "10.1016/s0065-3276(08)60339-1", "canonical orthogonalization";
    Almlof1982 = "10.1002/jcc.540030314", "direct SCF, and the guess from atomic densities";
    VanLenthe2006 = "10.1002/jcc.20393", "superposition of atomic densities as guess";
    HaserAhlrichs1989 = "10.1002/jcc.540100111", "screening with density changes, semi-direct SCF";
    Polack2020 = "10.1080/00268976.2020.1779834", "guess extrapolated over earlier geometries";
    Kolafa2004 = "10.1002/jcc.10385", "extrapolated densities applied to occupied orbitals";

    // Exchange-correlation functionals.
    KohnSham1965 = "10.1103/physrev.140.a1133", "density functional theory with orbitals";
    Pople1992 = "10.1016/0009-2614(92)85009-y", "Kohn-Sham equations in a basis set, with gradients of the density";
    Dirac1930 = "10.1017/s0305004100016108", "exchange energy of the electron gas";
    Bloch1929 = "10.1007/bf01340281", "exchange energy of the electron gas";
    Vosko1980 = "10.1139/p80-159", "VWN correlation of the electron gas";
    PerdewBurke1996 = "10.1103/physrevlett.77.3865", "PBE functional";
    PerdewBurke1997 = "10.1103/physrevlett.78.1396", "PBE functional";
    AdamoBarone1999 = "10.1063/1.478522", "PBE0 functional";
    ErnzerhofScuseria1999 = "10.1063/1.478401", "PBE0 functional";

    // Excited states.
    Casida1995 = "10.1142/9789812830586_0005", "excitation energies from (A - B)(A + B)";
    Olsen1988 = "10.1016/0021-9991(88)90081-2", "paired trial vectors for response equations";
    Stratmann1998 = "10.1063/1.477483", "excitations and de-excitations in one trial space";
    FurcheAhlrichs2002 = "10.1063/1.1508368", "gradients of excited states";
    ZhouParker2024 = "10.1021/acs.jctc.4c00577", "trial vectors and corrections from a minimal auxiliary basis";

    // Solvents.
    Marenich2009 = "10.1021/jp810292n", "SMD solvent model";
    Engelage2018 = "10.1002/chem.201803652", "SMD radii of bromine and iodine";
    Cances1997 = "10.1063/1.474659", "polarizable continuum by integral equations (IEF-PCM)";
    LangeHerbert2010 = "10.1063/1.3511297", "cavity whose points come and go smoothly";
    YorkKarplus1999 = "10.1021/jp992097l", "Gaussian charges on a smooth cavity";
    Kabsch1976 = "10.1107/s0567739476001873", "best superposition, by which the points of a cavity follow the atoms";
    SaadSchultz1986 = "10.1137/0907058", "GMRES";
    CammiMennucci1999 = "10.1063/1.478861", "linear response to a polarizable solvent";

    // Magnetic fields and optical activity.
    London1937 = "10.1051/jphysrad:01937008010039700", "orbitals with the phase of a magnetic field";
    Ditchfield1974 = "10.1080/00268977400100711", "integrals and first-order equations over London orbitals";
    Rosenfeld1929 = "10.1007/bf01342393", "optical rotation from electric and magnetic transition moments";
    Cheeseman2000 = "10.1021/jp993424s", "optical rotation of Hartree-Fock over London orbitals, without an origin";
    Norman2001 = "10.1063/1.1415081", "damped response: finite at resonance, with absorption as its imaginary part";

    // Convergence of the SCF.
    Pulay1980 = "10.1016/0009-2614(80)80396-4", "DIIS";
    Pulay1982 = "10.1002/jcc.540030413", "DIIS on the commutator of Fock and density matrix";
    HuYang2010 = "10.1063/1.3304922", "ADIIS";
    GarzaScuseria2012 = "10.1063/1.4740249", "ADIIS and DIIS mixed by the size of the error";
    DongLiu2026 = "10.1021/acs.jctc.6c00928", "turns of the energy as sign of a failing SCF";
    SeegerPople1977 = "10.1063/1.434318", "stability of a Hartree-Fock solution";
    Grimme2013 = "10.1063/1.4811331", "two-electron integrals of orbital pairs from atomic charges";
    Ohno1964 = "10.1007/bf00528281", "repulsion of charges on atoms";
    Davidson1975 = "10.1016/0021-9991(75)90065-0", "lowest eigenpairs of a large matrix";
    Bacskay1981 = "10.1016/0301-0104(81)85156-7", "second-order SCF";
    Steihaug1983 = "10.1137/0720042", "conjugate gradients within a trust radius";
    Chamberlain1982 = "10.1007/bfb0120945", "watchdog technique: a poor step judged with the one after it";

    // Integrals.
    Boys1950 = "10.1098/rspa.1950.0036", "integrals over Gaussian functions";
    ObaraSaika1986 = "10.1063/1.450106", "recurrences for integrals";
    HeadGordonPople1988 = "10.1063/1.455553", "horizontal recurrence after contraction";
    DupuisRysKing1976 = "10.1063/1.432807", "Rys quadrature";
    GolubWelsch1969 = "10.1090/s0025-5718-69-99647-1", "roots and weights of a quadrature from its recurrence";
    McMurchieDavidson1978 = "10.1016/0021-9991(78)90092-x", "integrals over Hermite Gaussians";
    AhmadiAlmlof1995 = "10.1016/0009-2614(95)01127-4", "density contracted into the primitives of a pair before integration";
    WhiteHeadGordon1996 = "10.1063/1.470986", "J engine";

    // Density fitting.
    Whitten1973 = "10.1063/1.1679012", "density fitting, Coulomb metric";
    Dunlap1979 = "10.1063/1.438728", "robust density fitting";
    Eichkorn1995 = "10.1016/0009-2614(95)00621-a", "fitted Coulomb energies of Kohn-Sham";
    Vahtras1993 = "10.1016/0009-2614(93)89151-7", "density fitting in the SCF";
    Weigend2002 = "10.1039/b204199p", "fitted exchange from occupied orbitals";
    Aquilante2006 = "10.1063/1.2360264", "local orbitals from the Cholesky factor of the density";
    VysotskiyCederbaum2011 = "10.1021/ct100533u", "single precision for fitted integrals";

    // Exchange on grids.
    Neese2009 = "10.1016/j.chemphys.2008.10.036", "seminumerical exchange (chain of spheres)";
    IzsakNeese2011 = "10.1063/1.3646921", "correction of the grid's overlap error";
    Laqua2020 = "10.1021/acs.jctc.9b00860", "linear-scaling seminumerical exchange";
    Laqua2021 = "10.1063/5.0045084", "single precision for small integrals of seminumerical exchange";
    Manzer2015 = "10.1063/1.4923369", "exchange between occupied orbitals and all functions only";
    TreutlerAhlrichs1995 = "10.1063/1.469408", "radial grid";
    Lebedev1976 = "10.1016/0041-5553(76)90100-2", "quadrature on the sphere";
    Stratmann1996 = "10.1016/0009-2614(96)00600-8", "partition of space among the atoms";
    Becke1988Cells = "10.1063/1.454033", "smooth partition of space among atoms of different size";
    Johnson1993 = "10.1063/1.464906", "derivatives of the grid's weights";

    // Derivatives of the energy.
    Pulay1969 = "10.1080/00268976900100941", "analytic gradient";
    GerrattMills1968 = "10.1063/1.1670299", "coupled-perturbed Hartree-Fock";
    Pople1979 = "10.1002/qua.560160825", "analytic second derivatives, iterative response equations";
    HestenesStiefel1952 = "10.6028/jres.049.044", "conjugate gradients";
    Stiefel1955 = "10.1007/bf02564277", "conjugate residuals";
    PaigeSaunders1975 = "10.1137/0712047", "minimum residuals for indefinite equations";
    OLeary1980 = "10.1016/0024-3795(80)90247-5", "block methods for many right-hand sides";

    // Properties.
    Mulliken1955 = "10.1063/1.1740588", "charges from the overlap populations";
    Mayer1983 = "10.1016/0009-2614(83)80005-0", "bond orders over functions that are not orthogonal";
    Wiberg1968 = "10.1016/0040-4020(68)88057-3", "bond orders over orthogonal functions";
    KarnaDupuis1991 = "10.1002/jcc.540120409", "hyperpolarizabilities, 2n + 1 rule";
    KomornickiMcIver1979 = "10.1063/1.437627", "Raman activities from gradients in a field";
    Frisch1986 = "10.1063/1.450121", "analytic derivatives of the polarizability";
    Hirshfeld1977 = "10.1007/bf00549096", "atomic charges from shares of the density";
    Lowdin1950 = "10.1063/1.1747632", "symmetric orthogonalization";

    // Geometry optimization.
    PulayFogarasi1992 = "10.1063/1.462844", "redundant internal coordinates";
    Peng1996 = "10.1002/(sici)1096-987x(19960115)17:1<49::aid-jcc5>3.0.co;2-0", "redundant internal coordinates, constraints";
    FischerAlmlof1992 = "10.1021/j100203a036", "first force constants";
    Broyden1970 = "10.1093/imamat/6.1.76", "BFGS update";
    Fletcher1970 = "10.1093/comjnl/13.3.317", "BFGS update";
    Goldfarb1970 = "10.1090/s0025-5718-1970-0258249-6", "BFGS update";
    Shanno1970 = "10.1090/s0025-5718-1970-0274029-x", "BFGS update";
    Powell1978 = "10.1007/bfb0067703", "damped update";
    MoreSorensen1983 = "10.1137/0904038", "step within a trust radius";
    WangSong2016 = "10.1063/1.4952956", "constraints met exactly";
    Lanczos1950 = "10.6028/jres.045.026", "lowest eigenvalue from products with vectors";
    DeglmannFurche2002 = "10.1063/1.1523393", "lowest curvature without a Hessian";
    Sharada2014 = "10.1063/1.4871660", "lowest curvature from differences of gradients";

    // Basis sets.
    Hehre1969 = "10.1063/1.1672392", "STO-3G";
    Hehre1970 = "10.1063/1.1673374", "STO-3G";
    Pietro1980 = "10.1021/ic50210a005", "STO-3G";
    PietroHehre1983 = "10.1002/jcc.540040215", "STO-3G";
    Binkley1980 = "10.1021/ja00523a008", "3-21G";
    Gordon1982 = "10.1021/ja00374a017", "3-21G, 6-31G";
    DobbsHehre1986 = "10.1002/jcc.540070313", "3-21G";
    DobbsHehre1987a = "10.1002/jcc.540080614", "3-21G";
    DobbsHehre1987b = "10.1002/jcc.540080615", "3-21G";
    Ditchfield1971 = "10.1063/1.1674902", "6-31G";
    Hehre1972 = "10.1063/1.1677527", "6-31G";
    DillPople1975 = "10.1063/1.430801", "6-31G";
    BinkleyPople1977 = "10.1063/1.433929", "6-31G";
    Francl1982 = "10.1063/1.444267", "6-31G and its polarization functions";
    Rassolov1998 = "10.1063/1.476673", "6-31G and its polarization functions";
    Rassolov2001 = "10.1002/jcc.1058", "6-31G and its polarization functions";
    HariharanPople1973 = "10.1007/bf00533485", "polarization functions of 6-31G";
    Clark1983 = "10.1002/jcc.540040303", "diffuse functions of 6-31G";
    Spitznagel1987 = "10.1002/jcc.540080807", "diffuse functions of 6-31G";
    Gill1992 = "10.1016/0009-2614(92)85807-m", "diffuse functions of 6-31G";
    Dunning1970 = "10.1063/1.1674408", "DZ";
    DunningHay1977 = "10.1007/978-1-4757-0887-5_1", "DZ";
    Dunning1989 = "10.1063/1.456153", "cc-pVXZ";
    WoonDunning1993 = "10.1063/1.464303", "cc-pVXZ";
    WoonDunning1994 = "10.1063/1.466439", "cc-pVXZ";
    Wilson1999 = "10.1063/1.478678", "cc-pVXZ";
    KoputPeterson2002 = "10.1021/jp026283u", "cc-pVXZ";
    BalabanovPeterson2005 = "10.1063/1.1998907", "cc-pVXZ";
    BalabanovPeterson2006 = "10.1063/1.2335444", "cc-pVXZ";
    Prascher2011 = "10.1007/s00214-010-0764-0", "cc-pVXZ";
    Kendall1992 = "10.1063/1.462569", "aug-cc-pVXZ";
    DeJong2001 = "10.1063/1.1329891", "cc-pVXZ-DK";
    WeigendAhlrichs2005 = "10.1039/b508541a", "def2 basis sets";
    Weigend2008 = "10.1002/jcc.20702", "def2-universal-JKFIT";
}

/// Whether each paper was used, by its place in the enum. One calculation per process, as for the log of events.
static USED: [AtomicBool; Paper::ALL.len()] = [const { AtomicBool::new(false) }; Paper::ALL.len()];

/// Marks papers whose ideas are put to work here. From any thread, and cheap enough for every shell quartet: a paper
/// marked before is only read.
#[inline]
pub fn used(papers: &[Paper]) {
    for &p in papers {
        let flag = &USED[p as usize];
        if !flag.load(Relaxed) {
            flag.store(true, Relaxed);
        }
    }
}

/// Forgets what was used.
pub fn clear() {
    USED.iter().for_each(|u| u.store(false, Relaxed));
}

/// The papers used so far, in the order of the enum.
pub fn all_used() -> Vec<Paper> {
    Paper::ALL.iter().copied().filter(|&p| USED[p as usize].load(Relaxed)).collect()
}

/// The paper of a DOI, in upper or lower case.
pub fn of_doi(doi: &str) -> Option<Paper> {
    Paper::ALL.iter().copied().find(|p| p.doi().eq_ignore_ascii_case(doi))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use super::*;

    #[test]
    fn dois_are_well_formed_and_there_once() {
        let dois: BTreeSet<&str> = Paper::ALL.iter().map(|p| p.doi()).collect();
        assert_eq!(dois.len(), Paper::ALL.len());
        for d in dois {
            let (prefix, name) = d.split_once('/').expect(d);
            let digits = prefix.strip_prefix("10.").expect(d);
            assert!(digits.len() >= 4 && digits.bytes().all(|b| b.is_ascii_digit()) && !name.is_empty(), "{d}");
            assert!(!d.contains(char::is_whitespace) && d == d.to_ascii_lowercase(), "{d}");
        }
    }

    /// A paper nothing marks can never be cited: every one is named in the code or in a basis set file.
    #[test]
    fn every_paper_is_marked_somewhere() {
        fn read(dir: &Path, out: &mut String) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    read(&path, out);
                } else if !path.ends_with("papers.rs") {
                    *out += &std::fs::read_to_string(&path).unwrap();
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let (mut code, mut data) = (String::new(), String::new());
        read(&root.join("src"), &mut code);
        read(&root.join("data/basis"), &mut data);
        let named: BTreeSet<&str> = code
            .split("Paper::")
            .skip(1)
            .map(|s| s.split(|c: char| !c.is_ascii_alphanumeric()).next().unwrap())
            .collect();
        let data = data.to_ascii_lowercase();
        let missing: Vec<_> = (Paper::ALL.iter())
            .filter(|p| !named.contains(format!("{p:?}").as_str()) && !data.contains(&format!("# cite {}:", p.doi())))
            .collect();
        assert!(missing.is_empty(), "never marked: {missing:?}");
    }
}
